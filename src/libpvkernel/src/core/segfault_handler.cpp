//
// MIT License
//
// © ESI Group, 2015
//
// Permission is hereby granted, free of charge, to any person obtaining a copy of
// this software and associated documentation files (the "Software"), to deal in
// the Software without restriction, including without limitation the rights to
// use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of
//
// the Software, and to permit persons to whom the Software is furnished to do so,
// subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS
//
// FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR
// COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER
// IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN
// CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
//

#include <pvkernel/core/PVLogger.h>
#include <pvkernel/core/segfault_handler.h>
#include <pvkernel/core/PVConfig.h>

#include <client/crash_report_database.h>
#include <client/crashpad_client.h>
#include <client/crashpad_info.h>
#include <client/settings.h>
#include <base/files/file_path.h>
#ifdef _WIN32
#include <base/strings/utf_string_conversions.h>
#endif
#ifdef __linux__
#include <util/posix/signals.h>

#include <signal.h>
#endif

#include <map>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <boost/dll/runtime_symbol_info.hpp>

#include <QDir>
#include <QFile>
#include <QIODevice>
#include <QProcess>
#include <QString>

#include <pvbase/general.h> // IWYU pragma: keep

namespace
{

#ifdef _WIN32
constexpr const char* EXE_SUFFIX = ".exe";
#else
constexpr const char* EXE_SUFFIX = "";
#endif

/* Crashpad paths are wide strings on Windows and narrow ones elsewhere. The
 * conversion has to go through UTF-8 rather than widening each byte, otherwise
 * a user directory holding non-ASCII characters is mangled.
 */
base::FilePath to_file_path(const std::string& path)
{
#ifdef _WIN32
	return base::FilePath(base::UTF8ToWide(path));
#else
	return base::FilePath(path);
#endif
}

std::string from_file_path(const base::FilePath& path)
{
#ifdef _WIN32
	return base::WideToUTF8(path.value());
#else
	return path.value();
#endif
}

#ifdef __linux__
// The actions of the crash signals right after Crashpad installed its handlers.
std::vector<std::pair<int, struct sigaction>> crashpad_actions;
#endif

} // namespace

std::string crash_report_database_path()
{
	return QDir::cleanPath(PVCore::PVConfig::user_dir() + SQUEY_CRASH_REPORTS_DIRNAME)
	    .toStdString();
}

namespace
{

/* Reports that have not reached the crash server yet. With uploads disabled the
 * handler does not leave every report pending: on macOS it marks them as
 * skipped right away, which files them under the completed ones. Both lists are
 * therefore walked, keeping only what was never uploaded.
 */
std::vector<crashpad::CrashReportDatabase::Report>
unsent_reports(crashpad::CrashReportDatabase& database)
{
	std::vector<crashpad::CrashReportDatabase::Report> reports;
	if (database.GetPendingReports(&reports) != crashpad::CrashReportDatabase::kNoError) {
		reports.clear();
	}

	std::vector<crashpad::CrashReportDatabase::Report> completed;
	if (database.GetCompletedReports(&completed) == crashpad::CrashReportDatabase::kNoError) {
		for (const crashpad::CrashReportDatabase::Report& report : completed) {
			if (not report.uploaded) {
				reports.push_back(report);
			}
		}
	}

	return reports;
}

/* Opening a database that is not there is the ordinary case before the first
 * crash, but Crashpad logs the failed stat() as an error. The directory is
 * therefore checked first, so that a run without any report stays quiet.
 */
std::unique_ptr<crashpad::CrashReportDatabase> open_existing_database()
{
	const std::string database_path = crash_report_database_path();
	if (not QDir(QString::fromStdString(database_path)).exists()) {
		return nullptr;
	}

	return crashpad::CrashReportDatabase::InitializeWithoutCreating(
	    to_file_path(database_path));
}

} // namespace

std::string pending_crash_report_path()
{
	std::unique_ptr<crashpad::CrashReportDatabase> database = open_existing_database();
	if (not database) {
		return {};
	}

	const crashpad::CrashReportDatabase::Report* most_recent = nullptr;
	const std::vector<crashpad::CrashReportDatabase::Report> reports = unsent_reports(*database);
	for (const crashpad::CrashReportDatabase::Report& report : reports) {
		if (most_recent == nullptr or report.creation_time > most_recent->creation_time) {
			most_recent = &report;
		}
	}

	return most_recent != nullptr ? from_file_path(most_recent->file_path) : std::string();
}

void discard_crash_report(const std::string& minidump_path)
{
	std::unique_ptr<crashpad::CrashReportDatabase> database = open_existing_database();
	if (not database) {
		return;
	}

	const std::vector<crashpad::CrashReportDatabase::Report> reports = unsent_reports(*database);
	for (const crashpad::CrashReportDatabase::Report& report : reports) {
		if (from_file_path(report.file_path) == minidump_path) {
			database->DeleteReport(report.uuid);
			return;
		}
	}
}

void init_segfault_handler()
{
	const std::string exe_dir = boost::dll::program_location().parent_path().string();
	const std::string handler_path = exe_dir + "/crashpad_handler" + EXE_SUFFIX;
	const std::string reporter_path = exe_dir + "/squey-crashreport" + EXE_SUFFIX;

	const std::string database_path = crash_report_database_path();
	QDir().mkpath(QString::fromStdString(database_path));

	// The database outlives the handler process, so a report that could not be
	// sent right after the crash is still offered on the next start-up.
	std::unique_ptr<crashpad::CrashReportDatabase> database =
	    crashpad::CrashReportDatabase::Initialize(to_file_path(database_path));
	if (not database or not database->GetSettings()) {
		PVLOG_ERROR("Could not initialize the crash report database in '%s'\n",
		            database_path.c_str());
		return;
	}

	// Crashpad never uploads on its own: squey-crashreport asks for consent
	// first and posts the minidump itself.
	database->GetSettings()->SetUploadsEnabled(false);

	// Left alone, Crashpad also hands the exception over to the crash reporter of
	// the system, which on macOS puts its own "Squey quit unexpectedly" window
	// next to ours. One report and one dialog are enough.
	crashpad::CrashpadInfo::GetCrashpadInfo()->set_system_crash_reporter_forwarding(
	    crashpad::TriState::kDisabled);

	// Annotations end up as fields of the crash report, which is what lets the
	// server group reports per product and version.
	const std::map<std::string, std::string> annotations = {
	    {"product", SQUEY_CRASH_REPORT_PRODUCT},
	    {"version", SQUEY_CURRENT_VERSION_STR},
	};

	const std::vector<std::string> arguments = {"--no-rate-limit"};

	static crashpad::CrashpadClient client;
	// squey-crashreport is spawned by the handler as soon as the minidump has
	// been written, so consent is asked for while the crash is still fresh. It
	// reads the report from the database, which the keep-report-for-crash-reporter
	// patch preserves: upstream deletes it, assuming the reporter reads the
	// minidump back from the Sentry envelope. The envelope is written all the
	// same, since the handler only spawns the reporter when it has one, and
	// squey-crashreport discards it.
	const bool started = client.StartHandler(
	    to_file_path(handler_path), to_file_path(database_path), to_file_path(database_path),
	    /* url */ std::string(), /* http_proxy */ std::string(), annotations, arguments,
	    /* restartable */ true, /* asynchronous_start */ false, /* attachments */ {},
	    /* screenshot */ base::FilePath(), /* wait_for_upload */ false,
	    to_file_path(reporter_path),
	    to_file_path(database_path + "/" + SQUEY_CRASH_ENVELOPE_FILENAME));

	if (not started) {
		PVLOG_ERROR("Could not start the crash handler '%s'\n", handler_path.c_str());
	}

#ifdef __linux__
	if (started) {
		for (int sig = 1; sig < NSIG; ++sig) {
			struct sigaction action = {};
			if (crashpad::Signals::IsCrashSignal(sig) and sigaction(sig, nullptr, &action) == 0) {
				crashpad_actions.emplace_back(sig, action);
			}
		}
	}
#endif

	// A report left over from a previous run: ask the user whether to send it.
	// Detached, so that a crash reporter still waiting for an answer does not
	// hold squey back. The database opened above is reused rather than opened a
	// second time, which would contend on its lock files.
	if (not unsent_reports(*database).empty()) {
		QProcess::startDetached(QString::fromStdString(reporter_path), {});
	}
}

void reclaim_crash_signals()
{
#ifdef __linux__
	for (const auto& [sig, action] : crashpad_actions) {
		// PortableCL steps over the integer divisions by zero of the OpenCL kernels,
		// which must not trap: it has to see SIGFPE first.
		if (sig != SIGFPE) {
			sigaction(sig, &action, nullptr);
		}
	}
#endif
}

/* The structures are those of the minidump format of Breakpad, minidump_format.h. */
std::optional<quint32> minidump_stream(const QByteArray& minidump, quint32 stream_type)
{
	constexpr quint32 SIGNATURE = 0x504d444d;      // MD_HEADER_SIGNATURE, "MDMP"
	constexpr qsizetype STREAM_COUNT = 8;          // in MDRawHeader
	constexpr qsizetype STREAM_DIRECTORY_RVA = 12; // in MDRawHeader
	constexpr qsizetype DIRECTORY_ENTRY_SIZE = 12; // MDRawDirectory
	constexpr qsizetype STREAM_RVA = 8;            // in MDRawDirectory

	if (minidump_field<quint32>(minidump, 0) != SIGNATURE) {
		return std::nullopt;
	}
	const std::optional<quint32> stream_count = minidump_field<quint32>(minidump, STREAM_COUNT);
	const std::optional<quint32> directory =
	    minidump_field<quint32>(minidump, STREAM_DIRECTORY_RVA);
	if (not stream_count or not directory) {
		return std::nullopt;
	}

	for (quint32 i = 0; i < *stream_count; ++i) {
		const qsizetype entry = *directory + qsizetype(i) * DIRECTORY_ENTRY_SIZE;
		const std::optional<quint32> type = minidump_field<quint32>(minidump, entry);
		if (not type) {
			return std::nullopt;
		}
		if (*type == stream_type) {
			return minidump_field<quint32>(minidump, entry + STREAM_RVA);
		}
	}

	return std::nullopt;
}

namespace
{

/* A MinidumpUTF8String of Crashpad, minidump_extensions.h: its length in bytes, then the bytes. */
std::optional<std::string> minidump_string(const QByteArray& minidump, qsizetype offset)
{
	const std::optional<quint32> length = minidump_field<quint32>(minidump, offset);
	const qsizetype text = offset + qsizetype(sizeof(quint32));
	if (not length or *length > minidump.size() - text) {
		return std::nullopt;
	}
	return std::string(minidump.constData() + text, *length);
}

} // namespace

/* The structures are those Crashpad adds to the minidump format, minidump_extensions.h. */
std::string crash_report_version(const std::string& minidump_path)
{
	constexpr quint32 CRASHPAD_INFO_STREAM = 0x43500001; // kMinidumpStreamTypeCrashpadInfo
	constexpr qsizetype SIMPLE_ANNOTATIONS_SIZE = 36;    // in MinidumpCrashpadInfo
	constexpr qsizetype SIMPLE_ANNOTATIONS_RVA = 40;     // in MinidumpCrashpadInfo
	constexpr qsizetype ENTRY_SIZE = 8;                  // MinidumpSimpleStringDictionaryEntry
	constexpr qsizetype VALUE_RVA = 4;                   // in MinidumpSimpleStringDictionaryEntry

	QFile file(QString::fromStdString(minidump_path));
	if (not file.open(QIODevice::ReadOnly)) {
		return {};
	}
	const QByteArray minidump = file.readAll();

	const std::optional<quint32> crashpad_info = minidump_stream(minidump, CRASHPAD_INFO_STREAM);
	if (not crashpad_info) {
		return {};
	}
	const std::optional<quint32> size =
	    minidump_field<quint32>(minidump, *crashpad_info + SIMPLE_ANNOTATIONS_SIZE);
	const std::optional<quint32> annotations =
	    minidump_field<quint32>(minidump, *crashpad_info + SIMPLE_ANNOTATIONS_RVA);
	if (not size or not annotations) {
		return {};
	}
	const std::optional<quint32> count = minidump_field<quint32>(minidump, *annotations);
	const qsizetype entries = *annotations + qsizetype(sizeof(quint32));
	if (not count or entries + qsizetype(*count) * ENTRY_SIZE > *annotations + qsizetype(*size)) {
		return {};
	}

	for (quint32 i = 0; i < *count; ++i) {
		const qsizetype entry = entries + qsizetype(i) * ENTRY_SIZE;
		const std::optional<quint32> key = minidump_field<quint32>(minidump, entry);
		const std::optional<quint32> value = minidump_field<quint32>(minidump, entry + VALUE_RVA);
		if (not key or not value) {
			return {};
		}
		if (minidump_string(minidump, *key) == "version") {
			return minidump_string(minidump, *value).value_or(std::string());
		}
	}

	return {};
}

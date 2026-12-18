//
// MIT License
//
// © Squey, 2026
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

/**
 * Checks that crash_report_version() reads the version a minidump records, which
 * is not necessarily the running one, and nothing from what is no report.
 */

#include <pvkernel/core/segfault_handler.h>
#include <pvkernel/core/squey_assert.h>

#include <QByteArray>
#include <QFile>
#include <QIODevice>
#include <QTemporaryDir>
#include <QtEndian>

#include <string>
#include <utility>
#include <vector>

using annotations_t = std::vector<std::pair<std::string, std::string>>;

/* A minidump holding nothing but the CrashpadInfo stream, with its annotations
 * laid out as Crashpad writes them: minidump_format.h of Breakpad for the
 * header and the directory, minidump_extensions.h of Crashpad for the rest.
 */
static QByteArray minidump_with(const annotations_t& annotations)
{
	constexpr quint32 HEADER_SIZE = 32;
	constexpr quint32 DIRECTORY_SIZE = 12;
	constexpr quint32 CRASHPAD_INFO_SIZE = 52;
	constexpr quint32 CRASHPAD_INFO = HEADER_SIZE + DIRECTORY_SIZE;
	constexpr quint32 DICTIONARY = CRASHPAD_INFO + CRASHPAD_INFO_SIZE;
	const quint32 dictionary_size = 4 + 8 * quint32(annotations.size());

	QByteArray minidump;
	const auto append = [&minidump](quint32 value) {
		const quint32 little_endian = qToLittleEndian(value);
		minidump.append(reinterpret_cast<const char*>(&little_endian), sizeof(little_endian));
	};

	QByteArray strings;
	std::vector<quint32> entries;
	const auto add_string = [&](const std::string& text) {
		entries.push_back(DICTIONARY + dictionary_size + quint32(strings.size()));
		const quint32 length = qToLittleEndian(quint32(text.size()));
		strings.append(reinterpret_cast<const char*>(&length), sizeof(length));
		strings.append(text.data(), qsizetype(text.size()));
		strings.append('\0');
	};
	for (const auto& [key, value] : annotations) {
		add_string(key);
		add_string(value);
	}

	// Signature, version, stream count, directory, checksum, time stamp, flags
	for (quint32 value : {0x504d444du, 0xa793u, 1u, HEADER_SIZE, 0u, 0u, 0u, 0u}) {
		append(value);
	}
	// The directory, then the stream: version, report and client UUIDs, location of
	// the annotations, location of the module list.
	for (quint32 value : {0x43500001u, CRASHPAD_INFO_SIZE, CRASHPAD_INFO, 1u}) {
		append(value);
	}
	minidump.append(32, '\0');
	for (quint32 value : {dictionary_size, DICTIONARY, 0u, 0u, quint32(annotations.size())}) {
		append(value);
	}
	for (quint32 entry : entries) {
		append(entry);
	}
	minidump.append(strings);
	return minidump;
}

static std::string version_of(const QTemporaryDir& dir, const QByteArray& content)
{
	const QString path = dir.filePath("report.dmp");
	QFile file(path);
	PV_ASSERT_VALID(file.open(QIODevice::WriteOnly | QIODevice::Truncate));
	PV_ASSERT_VALID(file.write(content) == content.size());
	file.close();
	return crash_report_version(path.toStdString());
}

int main()
{
	QTemporaryDir dir;
	PV_ASSERT_VALID(dir.isValid());

	const QByteArray older = minidump_with({{"product", "Squey"}, {"version", "5.2.1"}});
	PV_VALID(version_of(dir, older), std::string("5.2.1"));

	PV_VALID(version_of(dir, minidump_with({{"product", "Squey"}})), std::string());
	PV_VALID(version_of(dir, minidump_with({})), std::string());
	PV_VALID(version_of(dir, older.left(older.size() - 3)), std::string());
	PV_VALID(version_of(dir, QByteArray("not a minidump")), std::string());
	PV_VALID(crash_report_version(dir.filePath("missing.dmp").toStdString()), std::string());

	return 0;
}

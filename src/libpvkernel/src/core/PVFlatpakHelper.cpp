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

#include <pvkernel/core/PVFlatpakHelper.h>

#include <QByteArray>
#include <QDBusArgument>
#include <QDBusConnection>
#include <QDBusMessage>
#include <QDir>
#include <QFile>
#include <QHash>
#include <QMap>
#include <QMutex>
#include <QMutexLocker>
#include <QRegularExpression>
#include <QStringList>
#include <QTemporaryDir>

#include <optional>

namespace
{

/** The mount of the document portal in the sandbox, ending with a slash, where it has one. */
QString document_portal_mount(QString const& path)
{
	static const QStringList mounts = {
	    QDir::cleanPath(qEnvironmentVariable("XDG_RUNTIME_DIR") + "/doc") + "/",
	    QString("/run/flatpak/doc/")};
	for (QString const& mount : mounts) {
		if (mount.size() > 5 and path.startsWith(mount)) {
			return mount;
		}
	}
	return {};
}

/** The document of @p path, then the path in it, after the mount of the portal. */
QStringList document_parts(QString const& path)
{
	const QString clean = QDir::cleanPath(path);
	return clean.mid(document_portal_mount(clean).size()).split('/', Qt::SkipEmptyParts);
}

/**
 * Whether @p other is the file @p document of the portal: the sandbox has files of its own at
 * some paths of the host, as under /tmp, but hardly one of the size and the modification time
 * the portal gives from the file it serves.
 */
bool same_file(QString const& document, QString const& other)
{
	const QFileInfo served(document);
	const QFileInfo candidate(other);
	return served.isFile() and candidate.isFile() and candidate.isReadable() and
	       candidate.size() == served.size() and candidate.lastModified() == served.lastModified();
}

/**
 * The directories the portal mounted at @p mount handed over, by their path on the host: a
 * document of a directory holds that directory alone, one of a file that file.
 */
QHash<QString, QString> shared_directories(QString const& mount)
{
	QHash<QString, QString> directories;
	const QDir documents(mount);
	for (const QString& document : documents.entryList(QDir::Dirs | QDir::NoDotAndDotDot)) {
		const QDir content(documents.filePath(document));
		const QStringList names = content.entryList(QDir::Dirs | QDir::NoDotAndDotDot);
		if (names.size() != 1) {
			continue;
		}
		const QString directory = content.filePath(names.front());
		const QString host = PVCore::PVFlatpakHelper::host_path(directory);
		if (host != directory) {
			directories.insert(host, directory);
		}
	}
	return directories;
}

/** @p word as a POSIX shell reads it back. */
QString shell_quoted(QString const& word)
{
	static const QRegularExpression plain(QStringLiteral("^[\\w@%+=:,./-]+$"));
	if (plain.match(word).hasMatch()) {
		return word;
	}
	return "'" + QString(word).replace(QChar('\''), QStringLiteral(R"('\'')")) + "'";
}

} // namespace

bool PVCore::PVFlatpakHelper::is_document_portal_path(QString const& path)
{
	return is_flatpak() and not document_portal_mount(QDir::cleanPath(path)).isEmpty();
}

QString PVCore::PVFlatpakHelper::host_path(QString const& path)
{
	if (not is_document_portal_path(path)) {
		return path;
	}

	// <mount>/<document>/<name of the document>, then the path in it for a directory.
	const QString clean = QDir::cleanPath(path);
	const QString relative = clean.mid(document_portal_mount(clean).size());
	const QString document = relative.section('/', 0, 0);
	const QString inside = relative.section('/', 2);

	static QMutex mutex;
	static QHash<QString, QString> host_paths;
	// Until it fails to answer, as a portal older than GetHostPaths does: each call would wait.
	static bool portal_answers = true;
	QMutexLocker lock(&mutex);
	auto host = host_paths.find(document);
	if (host == host_paths.end()) {
		if (not portal_answers) {
			return path;
		}
		QDBusMessage call = QDBusMessage::createMethodCall(
		    "org.freedesktop.portal.Documents", "/org/freedesktop/portal/documents",
		    "org.freedesktop.portal.Documents", "GetHostPaths");
		call << QStringList{document};
		const QDBusMessage reply = QDBusConnection::sessionBus().call(call, QDBus::Block, 1000);
		QMap<QString, QByteArray> paths;
		if (reply.type() == QDBusMessage::ReplyMessage and not reply.arguments().isEmpty()) {
			reply.arguments().first().value<QDBusArgument>() >> paths;
		} else {
			portal_answers = false;
		}
		// Null-terminated, the portal says.
		QByteArray bytes = paths.value(document);
		if (bytes.endsWith('\0')) {
			bytes.chop(1);
		}
		host = host_paths.insert(document, QFile::decodeName(bytes));
	}

	if (host->isEmpty()) {
		return path;
	}
	return inside.isEmpty() ? *host : QDir(*host).filePath(inside);
}

QString PVCore::PVFlatpakHelper::direct_directory(QString const& path)
{
	const QString host = host_path(path);
	if (host == path) {
		return path;
	}
	const QTemporaryDir probe(QDir(host).filePath("squey-XXXXXX"));
	if (probe.isValid() and
	    QFileInfo(QDir(path).filePath(QFileInfo(probe.path()).fileName())).isDir()) {
		return host;
	}
	return path;
}

bool PVCore::PVFlatpakHelper::is_alone(QString const& path)
{
	// <document>/<name of the file>, where the files of a directory of the portal have more parts.
	return is_document_portal_path(path) and document_parts(path).size() == 2 and
	       QFileInfo(path).isFile();
}

QStringList PVCore::PVFlatpakHelper::with_siblings(QStringList const& paths)
{
	QStringList seen;
	seen.reserve(paths.size());
	std::optional<QHash<QString, QString>> directories;
	// Where the sandbox sees the file of the host @p host, which the portal serves at @p served:
	// on the host itself, else in the deepest of the directories the portal shared that hold it,
	// as they may hold one another; none otherwise.
	const auto in_sight = [&directories](QString const& served, QString const& host) {
		if (same_file(served, host)) {
			return host;
		}
		if (not directories) {
			directories = shared_directories(document_portal_mount(QDir::cleanPath(served)));
		}
		QString found;
		qsizetype found_depth = -1;
		for (auto directory = directories->cbegin(); directory != directories->cend();
		     ++directory) {
			const QString& host_directory = directory.key();
			const QString prefix =
			    host_directory.endsWith('/') ? host_directory : host_directory + '/';
			if (host.startsWith(prefix) and host_directory.size() > found_depth) {
				const QString inside = QDir(directory.value()).filePath(host.mid(prefix.size()));
				if (same_file(served, inside)) {
					found = inside;
					found_depth = host_directory.size();
				}
			}
		}
		return found;
	};
	for (const QString& path : paths) {
		// <document>/<name of the file>, where the files of a directory of the portal have more.
		const QStringList parts = document_parts(path);
		const QString host =
		    is_document_portal_path(path) and parts.size() == 2 ? host_path(path) : path;
		if (host == path) {
			seen << path;
			continue;
		}
		// The portal hands a symbolic link over under the name of the link, in the document of the
		// file it points to, which holds that file under its own name only: the path leads
		// nowhere. Looked for beside that file, the link has the files beside it in sight, such as
		// the format named after it.
		const QString served = QDir(document_portal_mount(QDir::cleanPath(path)) + parts.front())
		                           .filePath(QFileInfo(host).fileName());
		QStringList wanted{host};
		if (parts.back() != QFileInfo(host).fileName()) {
			wanted.prepend(QFileInfo(host).dir().filePath(parts.back()));
		}
		QString found;
		for (const QString& candidate : wanted) {
			found = in_sight(served, candidate);
			if (not found.isEmpty()) {
				break;
			}
		}
		if (found.isEmpty()) {
			found = QFileInfo(served).isFile() ? served : path;
		}
		seen << found;
	}
	return seen;
}

QString PVCore::PVFlatpakHelper::filesystem_override_command(QString const& host_directory)
{
	// Flatpak takes what follows a colon for the access mode, and a backslash for the escape of
	// the next character.
	QString filesystem = host_directory;
	filesystem.replace('\\', QStringLiteral("\\\\")).replace(':', QStringLiteral("\\:"));
	return QString("flatpak override --user %1 %2")
	    .arg(shell_quoted("--filesystem=" + filesystem),
	         shell_quoted(qEnvironmentVariable("FLATPAK_ID")));
}

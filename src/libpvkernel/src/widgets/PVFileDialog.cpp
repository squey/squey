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

#include <pvkernel/widgets/PVFileDialog.h>

#include <pvkernel/core/PVFlatpakHelper.h>
#include <pvkernel/core/PVWSLHelper.h>

#include <QAbstractItemModel>
#include <QCoreApplication>
#include <QDialog>
#include <QDir>
#include <QElapsedTimer>
#include <QEventLoop>
#include <QFileInfo>
#include <QListView>
#include <QString>

#include <string>
#include <utility>
#include <vector>

namespace
{

/** The folder of the host that @p folder, a folder of the sandbox of a Flatpak, shows. */
QString folder_on_host(QString const& folder)
{
	if (not PVCore::PVFlatpakHelper::is_document_portal_path(folder)) {
		return folder;
	}
	const QString host = PVCore::PVFlatpakHelper::host_path(folder);
	// The folder of the document of a file, which holds that file alone: that of the file.
	const QFileInfoList entries =
	    QDir(folder).entryInfoList(QDir::AllEntries | QDir::Hidden | QDir::NoDotAndDotDot);
	if (host != folder and entries.size() == 1 and entries.front().isFile()) {
		return QFileInfo(host).absolutePath();
	}
	return host;
}

/**
 * Opens @p dialog in @p dir, a directory, or in the one Qt opens it in when there is none, on
 * the host for a folder of the portal of a Flatpak sandbox. QFileDialog takes a path the sandbox
 * does not see for a file, and opens its parent, while the portal shows the folders of the host;
 * given none, it opens the folder of the last file chosen, which the portal may have served.
 */
void open_in(QFileDialog& dialog, QString const& dir)
{
	if (not PVCore::PVFlatpakHelper::is_flatpak()) {
		return;
	}
	const QString opened = dialog.directory().absolutePath();
	const QString folder = folder_on_host(dir.isEmpty() ? opened : dir);
	if (folder != opened or not QFileInfo::exists(folder)) {
		dialog.setDirectory(folder);
	}
}

/**
 * Where @p path is on the host, for a path of the portal of a Flatpak sandbox, which may name a
 * file the portal has no document of yet: one to save beside a file it handed over.
 */
QString on_host(QString const& path)
{
	if (not PVCore::PVFlatpakHelper::is_document_portal_path(path) or QFileInfo(path).isDir()) {
		return folder_on_host(path);
	}
	return QDir(PVCore::PVFlatpakHelper::host_directory_of(path))
	    .filePath(QFileInfo(path).fileName());
}

} // namespace

QString PVWidgets::PVFileDialog::getOpenFileName(QWidget* parent /* = nullptr */,
                                                 const QString& caption /* = QString() */,
                                                 const QString& dir /* = QString() */,
                                                 const QString& filter /* = QString() */,
                                                 QString* selectedFilter /* = nullptr */,
                                                 Options options /* = Options() */
                                                 )
{
	const QStringList schemes = QStringList(QStringLiteral("file"));
	const QUrl selectedUrl = getOpenFileUrl(parent, caption, QUrl::fromLocalFile(dir), filter,
	                                        selectedFilter, options, schemes);
	return selectedUrl.toLocalFile();
}

QStringList PVWidgets::PVFileDialog::getOpenFileNames(QWidget* parent /* = nullptr */,
                                                      const QString& caption /* = QString() */,
                                                      const QString& dir /* = QString() */,
                                                      const QString& filter /* = QString() */,
                                                      QString* selectedFilter /* = nullptr */,
                                                      Options options /* = Options() */
                                                      )
{
	const QStringList schemes = QStringList(QStringLiteral("file"));
	const QList<QUrl> selectedUrls = getOpenFileUrls(parent, caption, QUrl::fromLocalFile(dir),
	                                                 filter, selectedFilter, options, schemes);
	QStringList fileNames;
	fileNames.reserve(selectedUrls.size());
	for (const QUrl& url : selectedUrls)
		fileNames << url.toLocalFile();
	return fileNames;
}

QString PVWidgets::PVFileDialog::getExistingDirectory(QWidget* parent /* = nullptr */,
                                                      const QString& caption /* = QString() */,
                                                      const QString& dir /* = QString() */,
                                                      Options options /* = ShowDirsOnly */
                                                      )
{
	const QStringList schemes = QStringList(QStringLiteral("file"));
	const QUrl selectedUrl =
	    getExistingDirectoryUrl(parent, caption, QUrl::fromLocalFile(dir), options, schemes);
	return selectedUrl.toLocalFile();
}

QString PVWidgets::PVFileDialog::getSaveFileName(QWidget* parent /* = nullptr */,
                                                 const QString& caption /* = QString() */,
                                                 const QString& dir /* = QString() */,
                                                 const QString& filter /* = QString() */,
                                                 QString* selectedFilter /* = nullptr */,
                                                 Options options /* = Options() */,
                                                 const QString& default_suffix /* = QString() */
                                                 )
{
	const QStringList schemes = QStringList(QStringLiteral("file"));
	const QUrl selectedUrl = getSaveFileUrl(parent, caption, QUrl::fromLocalFile(dir), filter,
	                                        selectedFilter, options, schemes, default_suffix);
	return selectedUrl.toLocalFile();
}

QUrl PVWidgets::PVFileDialog::getOpenFileUrl(
    QWidget* parent /* = nullptr */,
    const QString& caption /* = QString() */,
    const QUrl& dir /* = QString() */,
    const QString& filter_string /* = QString() */,
    QString* selectedFilter /* = nullptr */,
    Options options /* = Options() */,
    const QStringList& supportedSchemes /* = QStringList() */)
{
	wait_for_portal();
	QFileDialog dialog(parent, caption, dir.toLocalFile(), filter_string);
	dialog.setOptions(options);
	dialog.setSupportedSchemes(supportedSchemes);
	if (selectedFilter && !selectedFilter->isEmpty())
		dialog.selectNameFilter(*selectedFilter);
	open_in(dialog, dir.toLocalFile());
	if (exec(dialog) == QDialog::Accepted) {
		if (selectedFilter)
			*selectedFilter = dialog.selectedNameFilter();
		return dialog.selectedUrls().value(0);
	}
	return {};
}

QList<QUrl>
PVWidgets::PVFileDialog::getOpenFileUrls(QWidget* parent /* = nullptr */,
                                         const QString& caption /* = QString() */,
                                         const QUrl& dir /* = QString() */,
                                         const QString& filter_string /* = QString() */,
                                         QString* selectedFilter /* = nullptr */,
                                         Options options /* = Options() */,
                                         const QStringList& supportedSchemes /* = QStringList() */)
{
	wait_for_portal();
	QFileDialog dialog(parent, caption, dir.toLocalFile(), filter_string);
	dialog.setOptions(options);
	dialog.setFileMode(QFileDialog::ExistingFiles);
	dialog.setSupportedSchemes(supportedSchemes);
	if (selectedFilter && !selectedFilter->isEmpty())
		dialog.selectNameFilter(*selectedFilter);
	open_in(dialog, dir.toLocalFile());
	if (exec(dialog) == QDialog::Accepted) {
		if (selectedFilter)
			*selectedFilter = dialog.selectedNameFilter();
		return dialog.selectedUrls();
	}
	return {};
}

QUrl PVWidgets::PVFileDialog::getExistingDirectoryUrl(
    QWidget* parent /* = nullptr */,
    const QString& caption /* = QString() */,
    const QUrl& dir /* = QString() */,
    Options options /* = Options() */,
    const QStringList& supportedSchemes /* = QStringList() */)
{
	wait_for_portal();
	QFileDialog dialog(parent, caption, dir.toLocalFile());
	dialog.setOptions(options);
	dialog.setFileMode(QFileDialog::Directory);
	dialog.setSupportedSchemes(supportedSchemes);
	open_in(dialog, dir.toLocalFile());
	if (exec(dialog) == QDialog::Accepted)
		return dialog.selectedUrls().value(0);
	return {};
}

QUrl PVWidgets::PVFileDialog::getSaveFileUrl(
    QWidget* parent /* = nullptr */,
    const QString& caption /* = QString() */,
    const QUrl& dir /* = QUrl() */,
    const QString& filter /* = QString() */,
    QString* selectedFilter /* = nullptr */,
    Options options /* = Options() */,
    const QStringList& supportedSchemes /* = QStringList() */,
    const QString& default_suffix /* = QString() */
    )
{
	wait_for_portal();
	const QString path = on_host(dir.toLocalFile());
	QFileDialog dialog(parent, caption, path, filter);
	dialog.setOptions(options);
	dialog.setFileMode(QFileDialog::AnyFile);
	dialog.setSupportedSchemes(supportedSchemes);
	dialog.setAcceptMode(QFileDialog::AcceptSave);
	// The portal grants the file of the name typed, and Qt would add the suffix to it after.
	if (not PVCore::PVFlatpakHelper::is_flatpak()) {
		dialog.setDefaultSuffix(default_suffix);
	}
	if (selectedFilter && !selectedFilter->isEmpty())
		dialog.selectNameFilter(*selectedFilter);
	open_in(dialog,
	        path.isEmpty() or QFileInfo(path).isDir() ? path : QFileInfo(path).absolutePath());
	if (exec(dialog) == QDialog::Accepted) {
		if (selectedFilter)
			*selectedFilter = dialog.selectedNameFilter();
		return dialog.selectedUrls().value(0);
	}
	return {};
}

int PVWidgets::PVFileDialog::exec(QFileDialog& dialog)
{
	customize_for_wsl(dialog);
	const int result = dialog.exec();

	// Children are destroyed in the order they were added, and the dialog of Qt adds its file
	// system model before the views showing it. A model resets the persistent indexes it tracks as
	// it is destroyed, but not those it lost track of: on Windows, QFileSystemModel renames a
	// directory to its case on disk without updating the visible children of its parent, and
	// sort() then moves the persistent indexes of that directory to row -1, out of its table. A
	// view releasing one of them after the model reads freed memory.
	for (QAbstractItemModel* model :
	     dialog.findChildren<QAbstractItemModel*>(Qt::FindDirectChildrenOnly)) {
		// Taken off and back on, the model goes to the end of the list.
		model->setParent(nullptr);
		model->setParent(&dialog);
	}

	return result;
}

void PVWidgets::PVFileDialog::wait_for_portal()
{
	if (not PVCore::PVFlatpakHelper::is_flatpak()) {
		return;
	}

	// Qt asks the portal which version of its file dialog it serves in an asynchronous call, and
	// opens its own dialog until the answer comes: one that only browses the sandbox. The answer
	// takes a few tens of milliseconds, enough for a dialog opened as Squey starts, such as the
	// one finding a file of an investigation given on the command line. Only the event loop
	// delivers it, and a dialog of Qt is the only sign of it: one with a list of files.
	static const bool answered = []() {
		static constexpr qint64 TIMEOUT_MS = 1000;
		QElapsedTimer clock;
		clock.start();
		while (not QFileDialog().findChildren<QListView*>().isEmpty()) {
			if (clock.elapsed() >= TIMEOUT_MS) {
				// No portal: the dialog of Qt it is.
				return false;
			}
			QCoreApplication::processEvents(
			    QEventLoop::WaitForMoreEvents | QEventLoop::ExcludeUserInputEvents, 20);
		}
		return true;
	}();
	(void)answered;
}

void PVWidgets::PVFileDialog::customize_for_wsl(QFileDialog& dialog)
{
	// https://stackoverflow.com/questions/44568065/how-to-add-custom-items-to-qfiledialog

	if (PVCore::PVWSLHelper::is_microsoft_wsl()) {

		if (dialog.directory().isEmpty()) {
			dialog.setDirectory(QString::fromStdString(PVCore::PVWSLHelper::user_directory()));
		}

		QList<QUrl> drives;

		drives << QUrl::fromLocalFile(
		    QDir(QString::fromStdString(PVCore::PVWSLHelper::user_directory())).absolutePath());
		drives << QUrl::fromLocalFile(QDir("/").absolutePath());
		for (const std::pair<std::string, std::string>& drive :
		     PVCore::PVWSLHelper::drives_list()) {
			drives << QUrl::fromLocalFile(
			    QDir(QString::fromStdString(drive.second)).absolutePath());
		}

		dialog.setSidebarUrls(drives);
	}
}

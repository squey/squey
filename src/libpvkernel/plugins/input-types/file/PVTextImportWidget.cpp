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

#include "PVTextImportWidget.h"
#include "PVInputTypeFilename.h"

#include <pvkernel/core/PVClassLibrary.h>
#include <pvkernel/core/PVFlatpakHelper.h>
#include <pvkernel/core/PVTaskProgress.h>
#include <pvkernel/rush/PVFileDescription.h>
#include <pvkernel/rush/PVFormatDetection.h>
#include <pvkernel/rush/PVSourceCreatorFactory.h>
#include <pvkernel/widgets/PVFileDialog.h>
#include <pvkernel/widgets/PVImportColumnsWidget.h>
#include <pvkernel/widgets/PVImportFilesWidget.h>
#include <pvkernel/widgets/PVImportMessage.h>
#include <pvkernel/widgets/PVModdedIcon.h>

#include <QButtonGroup>
#include <QDir>
#include <QFile>
#include <QFileInfo>
#include <QGridLayout>
#include <QHash>
#include <QHBoxLayout>
#include <QLabel>
#include <QLineEdit>
#include <QPushButton>
#include <QRadioButton>
#include <QVBoxLayout>

#include <algorithm>
#include <memory>
#include <optional>
#include <stdexcept>

PVRush::PVTextImportWidget::PVTextImportWidget(PVInputTypeFilename const& type, QWidget* parent)
    : PVImportWidget(parent)
    , _type(type)
    , _files(new PVWidgets::PVImportFilesWidget(
          tr("Import text files"), tr("All files (*)"), type.icon()))
    , _detected(new QRadioButton(tr("The one next to the files, else detected from their lines")))
#ifdef __linux__
    , _folder_note(new PVWidgets::PVImportMessage(
          Severity::warning,
          tr("Squey can only see these files, not the format files next to them. %1")
              .arg(QString("<a href=\"folder\">%1</a>")
                       .arg(tr("Give Squey access to their folder")))))
#endif
    , _from_file(new QRadioButton(tr("From a file:")))
    , _format_path(new QLineEdit)
    , _made(new QRadioButton(tr("Made in the format builder")))
    , _edit(
          new QPushButton(PVModdedIcon("pen-to-square"), " " + tr("Edit in the format builder...")))
    , _columns(new PVWidgets::PVImportColumnsWidget(false))
{
	_detected->setObjectName("import_format_detected");
	_from_file->setObjectName("import_format_from_file");
	_format_path->setObjectName("import_format_path");
	_made->setObjectName("import_format_made");
	_edit->setObjectName("import_format_edit");
	_made->hide();
	_edit->setEnabled(false);
	_detected->setChecked(true);
	_columns->hide();
	auto* browse = new QPushButton(PVModdedIcon("folder-open"), " " + tr("Browse..."));

#ifdef __linux__
	// Only the portal of a Flatpak sandbox hands files over alone.
	_folder_note->label()->setObjectName("import_show_folder");
	_folder_note->label()->setTextInteractionFlags(Qt::TextBrowserInteraction);
	_folder_note->hide();
	connect(_detected, &QRadioButton::toggled, this, &PVTextImportWidget::update_folder_note);
	connect(_folder_note->label(), &QLabel::linkActivated, this, &PVTextImportWidget::show_folder);
#endif

	// A group of their own: left to their auto-exclusivity, the radio buttons of the files, in the
	// same widget, kept checking one of these from unchecking the others.
	auto* formats = new QButtonGroup(this);
	formats->addButton(_detected);
	formats->addButton(_from_file);
	formats->addButton(_made);
	auto* format_layout = new QGridLayout;
	int row = 0;
	format_layout->addWidget(_detected, row++, 0, 1, 3);
#ifdef __linux__
	format_layout->addWidget(_folder_note, row++, 0, 1, 3);
#endif
	format_layout->addWidget(_from_file, row, 0);
	format_layout->addWidget(_format_path, row, 1);
	format_layout->addWidget(browse, row++, 2);
	format_layout->addWidget(_made, row, 0, 1, 3);
	auto* edit_layout = new QHBoxLayout;
	edit_layout->addWidget(_edit);
	edit_layout->addStretch();

	auto* layout = new QVBoxLayout(this);
	layout->setContentsMargins(0, 0, 0, 0);
	layout->addWidget(_files);
	layout->addWidget(PVWidgets::PVImportWidget::section_title(tr("Format")));
	layout->addLayout(format_layout);
	layout->addLayout(edit_layout);
	layout->addWidget(_columns);

	connect(_files, &PVWidgets::PVImportFilesWidget::paths_changed, this, [this]() {
		// Formats and investigations, which a dialog of all files lets the user choose along.
		QStringList kept;
		for (const QString& path : _files->paths()) {
			const QString suffix = QFileInfo(path).suffix().toLower();
			if (suffix != "format" and suffix != "pvi") {
				kept << path;
			}
		}
		if (kept != _files->paths()) {
			_files->set_paths(kept);
			return;
		}
		_edit->setEnabled(not kept.isEmpty());
		name_format_next_to_files();
#ifdef __linux__
		update_folder_note();
#endif
		Q_EMIT ready_changed();
	});
	connect(_files, &PVWidgets::PVImportFilesWidget::sources_changed, this, [this]() {
		name_format_next_to_files();
		Q_EMIT ready_changed();
	});
	connect(_from_file, &QRadioButton::toggled, this, [this]() {
		show_columns();
		Q_EMIT ready_changed();
	});
	connect(_made, &QRadioButton::toggled, this, [this]() {
		show_columns();
		Q_EMIT ready_changed();
	});
	connect(_format_path, &QLineEdit::textEdited, this, [this](QString const& text) {
		_format_chosen = true;
		_format_file = text;
		_from_file->setChecked(true);
		show_columns();
		Q_EMIT ready_changed();
	});
	connect(browse, &QPushButton::clicked, this, &PVTextImportWidget::choose_format);
	// A format file it does not have yet, "From a file" needs.
	connect(_from_file, &QRadioButton::clicked, this, [this]() {
		if (_format_file.isEmpty()) {
			choose_format();
		}
	});
	connect(_edit, &QPushButton::clicked, this, &PVTextImportWidget::edit_format);
}

bool PVRush::PVTextImportWidget::is_ready() const
{
	return not _files->paths().isEmpty() and
	       (not _from_file->isChecked() or not _format_file.isEmpty());
}

std::vector<PVWidgets::PVImportWidget::source_t> PVRush::PVTextImportWidget::sources() const
{
	std::vector<source_t> sources;
	for (const QStringList& paths : _files->sources()) {
		if (paths.size() > _type.max_files_per_source()) {
			throw std::runtime_error(
			    tr("A source of %1 files opens more files than the system lets Squey open at once: "
			       "import them as one source each, or raise the limit of open files.")
			        .arg(paths.size())
			        .toStdString());
		}
		QList<PVInputDescription_p> inputs;
		for (const QString& path : paths) {
			inputs << PVInputDescription_p(new PVFileDescription(path, paths.size() > 1));
		}
		if (_made->isChecked()) {
			sources.emplace_back(inputs, PVFormat(_made_format.documentElement()));
		} else {
			sources.emplace_back(inputs, _from_file->isChecked() ? format_of(_format_file)
			                                                     : format_next_to(inputs));
		}
	}
	return sources;
}

void PVRush::PVTextImportWidget::set_paths(QStringList const& paths)
{
	_files->set_paths(paths);
}

void PVRush::PVTextImportWidget::add_paths(QStringList const& paths)
{
	QStringList files;
	for (const QString& path : paths) {
		if (QFileInfo(path).suffix().compare("format", Qt::CaseInsensitive) == 0) {
			set_format(path);
		} else {
			files << path;
		}
	}
	_files->add_paths(files);
}

void PVRush::PVTextImportWidget::set_format(QString const& path)
{
	_format_chosen = true;
	show_format_file(PVCore::PVFlatpakHelper::with_siblings({path}).front());
	_from_file->setChecked(true);
	show_columns();
	// Checked already, "From a file" tells nothing of the file it has now.
	Q_EMIT ready_changed();
}

void PVRush::PVTextImportWidget::set_edited_format(QDomDocument const& format)
{
	_made_format = format;
	_made->show();
	_made->setChecked(true);
	show_columns();
}

void PVRush::PVTextImportWidget::edit_format()
{
	const PVInputDescription_p input(new PVFileDescription(_files->paths().front(), false));
	const PVInputType_p type = LIB_CLASS(PVInputType)::get().get_class_by_name(_type.name());
	QString path;
	if (_made->isChecked()) {
		Q_EMIT format_edit_requested(_made_format, input, type);
		return;
	}
	if (_from_file->isChecked()) {
		path = _format_file;
	} else {
		path = format_next_to({input}).get_full_path();
	}
	if (not path.isEmpty()) {
		QFile file(path);
		QDomDocument document;
		if (not file.open(QIODevice::ReadOnly) or not document.setContent(&file)) {
			Q_EMIT message(Severity::critical,
			               tr("The format '%1' cannot be read.").arg(path).toHtmlEscaped());
			return;
		}
		Q_EMIT format_edit_requested(document, input, type);
		return;
	}

	auto detected = std::make_shared<QDomDocument>();
	run_task(
	    tr("Detecting the format of %1").arg(input->human_name()),
	    [detected, input, type](PVCore::PVTaskProgress& progress) {
		    try {
			    *detected = detect_format_document(
			        input, PVSourceCreatorFactory::get_by_input_type(type), &progress);
		    } catch (const PVFormatInvalid&) {
			    // The user makes one from none then.
		    }
	    },
	    [this, detected, input, type](bool completed) {
		    if (completed) {
			    Q_EMIT format_edit_requested(*detected, input, type);
		    }
	    });
}

void PVRush::PVTextImportWidget::choose_format()
{
	QString folder = folder_of_files();
	if (folder.isEmpty() and not _format_file.isEmpty()) {
		folder = PVCore::PVFlatpakHelper::host_directory_of(_format_file);
	}
	const QString path = PVWidgets::PVFileDialog::getOpenFileName(this, tr("Load format from..."),
	                                                              folder, tr("Formats (*.format)"));
	if (not path.isEmpty()) {
		set_format(path);
	}
}

QString PVRush::PVTextImportWidget::folder_of_files() const
{
	QHash<QString, qsizetype> files_in;
	QString folder;
	qsizetype most = 0;
	for (const QString& path : _files->paths()) {
		const QString of_path = PVCore::PVFlatpakHelper::host_directory_of(path);
		if (const qsizetype count = ++files_in[of_path]; count > most) {
			most = count;
			folder = of_path;
		}
	}
	return folder;
}

PVRush::PVFormat
PVRush::PVTextImportWidget::format_next_to(QList<PVInputDescription_p> const& inputs) const
{
	hash_formats found;
	for (const PVInputDescription_p& input : inputs) {
		_type.get_custom_formats(input, found);
	}
	// Several, the files do not agree on one.
	return found.size() == 1 ? found.first() : PVFormat();
}

QString PVRush::PVTextImportWidget::format_next_to_sources() const
{
	QString shared;
	for (const QStringList& paths : _files->sources()) {
		// As format_next_to() finds it: the one the files of the source agree on.
		QString found;
		for (const QString& path : paths) {
			const QString format = PVInputTypeFilename::format_path_next_to(path);
			if (format.isEmpty()) {
				continue;
			}
			if (not found.isEmpty() and format != found) {
				return {};
			}
			found = format;
		}
		if (found.isEmpty() or (not shared.isEmpty() and found != shared)) {
			return {};
		}
		shared = found;
	}
	return shared;
}

void PVRush::PVTextImportWidget::name_format_next_to_files()
{
	if (_format_chosen or _made->isChecked()) {
		return;
	}
	const QString found = format_next_to_sources();
	show_format_file(found);
	(found.isEmpty() ? _detected : _from_file)->setChecked(true);
	show_columns();
}

void PVRush::PVTextImportWidget::show_format_file(QString const& path)
{
	_format_file = path;
	_format_path->setText(QDir::toNativeSeparators(PVCore::PVFlatpakHelper::host_path(path)));
}

void PVRush::PVTextImportWidget::show_columns()
{
	std::vector<PVWidgets::PVImportColumnsWidget::Column> columns;
	try {
		std::optional<PVFormat> format;
		if (_made->isChecked()) {
			format.emplace(_made_format.documentElement());
		} else if (_from_file->isChecked() and QFileInfo(_format_file).isFile()) {
			format.emplace(_format_file, _format_file);
		}
		if (format) {
			for (const PVAxisFormat& axis : format->get_axes()) {
				columns.push_back({axis.get_name(), axis.get_type(), std::nullopt});
			}
		}
	} catch (const std::exception&) {
		// Nothing to list: the import tells what is wrong with the format.
		columns.clear();
	}
	_columns->set_columns(columns);
	_columns->setVisible(not columns.empty());
}

#ifdef __linux__
void PVRush::PVTextImportWidget::update_folder_note()
{
	_folder_note->setVisible(
	    _detected->isChecked() and
	    std::ranges::any_of(_files->paths(), &PVCore::PVFlatpakHelper::is_alone));
}

void PVRush::PVTextImportWidget::show_folder()
{
	const QStringList paths = _files->paths();
	const auto alone = std::ranges::find_if(paths, &PVCore::PVFlatpakHelper::is_alone);
	if (alone == paths.end()) {
		return;
	}
	const QString folder = PVWidgets::PVFileDialog::getExistingDirectory(
	    this, tr("Give Squey access to the folder of the files"),
	    PVCore::PVFlatpakHelper::host_directory_of(*alone));
	if (not folder.isEmpty()) {
		// Where the portal shows them now, along with the files beside them.
		_files->set_paths(paths);
	}
}
#endif

/* * MIT License
 *
 * © Squey, 2026
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy of
 * this software and associated documentation files (the "Software"), to deal in
 * the Software without restriction, including without limitation the rights to
 * use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of
 *
 * the Software, and to permit persons to whom the Software is furnished to do so,
 * subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included in all
 * copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS
 *
 * FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR
 * COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER
 * IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN
 * CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
 */

#ifndef SQUEY_PVTEXTIMPORTWIDGET_H
#define SQUEY_PVTEXTIMPORTWIDGET_H

#include <pvkernel/widgets/PVImportWidget.h>

class QLineEdit;
class QPushButton;
class QRadioButton;

namespace PVWidgets
{
class PVImportColumnsWidget;
class PVImportFilesWidget;
class PVImportMessage;
} // namespace PVWidgets

namespace PVRush
{

class PVInputTypeFilename;

/**
 * What the import page asks for text files: the files, whether they make one source or one each,
 * and their format, either one found next to them or else detected from their lines, one the
 * user chooses, or one the user makes in the format builder of the page, with its columns.
 */
class PVTextImportWidget : public PVWidgets::PVImportWidget
{
	Q_OBJECT

  public:
	explicit PVTextImportWidget(PVInputTypeFilename const& type, QWidget* parent = nullptr);

  public:
	bool is_ready() const override;
	/**
	 * With an empty format where none was found next to the files, which the import detects then.
	 *
	 * @throw std::runtime_error if a source has more files than can be open at once, or if the
	 * chosen format cannot be read
	 */
	std::vector<source_t> sources() const override;
	void set_paths(QStringList const& paths) override;
	bool takes_files() const override { return true; }
	/** But a format among @p paths, the one to read the files with then. */
	void add_paths(QStringList const& paths) override;
	void set_format(QString const& path) override;
	void set_edited_format(QDomDocument const& format) override;

  private:
	/** Opens the dialog of formats in folder_of_files(), else in that of the format chosen. */
	void choose_format();
	/** The folder on the host that holds the most of the files, that of the first in a tie. */
	QString folder_of_files() const;
	/**
	 * Asks the page to edit the format chosen, the one next to the files, or else the one
	 * detected from the first file, as a task of the page.
	 */
	void edit_format();
#ifdef __linux__
	/**
	 * Asks the portal of the Flatpak sandbox for the folder of the first of the files it handed
	 * over alone, where Squey then sees the files beside them, such as their format.
	 */
	void show_folder();
	/** Shows the note of the files handed over alone while the format is to find beside them. */
	void update_folder_note();
#endif
	/** That found next to the files of @p inputs, or an empty one to detect. */
	PVFormat format_next_to(QList<PVInputDescription_p> const& inputs) const;
	/** The format next to the files of each source, the same for all of them; none otherwise. */
	QString format_next_to_sources() const;
	/** Names the format next to the files of all the sources, unless the user chose or made one. */
	void name_format_next_to_files();
	/** Reads the format at @p path, which the line shows by its path on the host. */
	void show_format_file(QString const& path);
	/** Lists the columns of the format chosen or made, as long as it can be read. */
	void show_columns();

  private:
	PVInputTypeFilename const& _type;
	PVWidgets::PVImportFilesWidget* _files;
	QRadioButton* _detected;
#ifdef __linux__
	/** Under _detected, while the portal of the Flatpak sandbox hands files over alone. */
	PVWidgets::PVImportMessage* _folder_note;
#endif
	QRadioButton* _from_file;
	QLineEdit* _format_path;
	QRadioButton* _made;
	QPushButton* _edit;
	PVWidgets::PVImportColumnsWidget* _columns;
	/** Where the format of _format_path is read from, which it shows by its path on the host. */
	QString _format_file;
	/** Whether the user chose the format of _format_path, which the files then leave alone. */
	bool _format_chosen = false;
	/** Once the user made one. */
	QDomDocument _made_format;
};

} // namespace PVRush

#endif // SQUEY_PVTEXTIMPORTWIDGET_H

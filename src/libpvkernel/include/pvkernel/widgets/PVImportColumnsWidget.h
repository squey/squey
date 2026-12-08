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

#ifndef __PVWIDGETS_PVIMPORTCOLUMNSWIDGET_H__
#define __PVWIDGETS_PVIMPORTCOLUMNSWIDGET_H__

#include <pvkernel/export.h>

#include <QString>
#include <QStringList>
#include <QWidget>

#include <optional>
#include <vector>

class QLabel;
class QLineEdit;
class QTreeWidget;

namespace PVWidgets
{

/**
 * The columns an import gives, with their type, which the user may search: checkable, for the
 * user to choose those to import, or listed only, for an import that imports them all.
 */
class PVKERNEL_EXPORT PVImportColumnsWidget : public QWidget
{
	Q_OBJECT

  public:
	struct Column {
		QString name;
		QString type;
		/** The share of the rows that give it a value, from 0 to 1, if it is known. */
		std::optional<double> fill_rate;
	};

  public:
	explicit PVImportColumnsWidget(bool checkable, QWidget* parent = nullptr);

  public:
	/** Lists @p columns, those named @p checked checked, or all of them if none. */
	void set_columns(const std::vector<Column>& columns, const QStringList& checked = {});

	/** The names of the columns checked, or none if all of them are. */
	QStringList checked() const;

	/** Whether a column is checked. */
	bool any_checked() const;

  Q_SIGNALS:
	/** The columns listed, or those checked, changed. */
	void changed();

  private:
	void update_count();

  private:
	bool _checkable;
	QLineEdit* _search;
	QTreeWidget* _columns;
	QLabel* _count;
};

} // namespace PVWidgets

#endif // __PVWIDGETS_PVIMPORTCOLUMNSWIDGET_H__

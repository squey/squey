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

#include <pvkernel/widgets/PVImportFilterWidget.h>

#include <pvkernel/widgets/PVImportWidget.h>

#include <QLabel>
#include <QPlainTextEdit>
#include <QVBoxLayout>

#include <utility>

PVWidgets::PVImportFilterWidget::PVImportFilterWidget(QWidget* parent) : QWidget(parent)
{
	_columns = new PVImportColumnsWidget(true);

	_row_filter = new QPlainTextEdit;
	_row_filter->setPlaceholderText(R"(event_type = 'alert' AND "dns.rrname" LIKE '%.org')");
	_row_filter->setMaximumHeight(_row_filter->fontMetrics().lineSpacing() * 5);
	auto* row_filter_help = new QLabel(
	    tr("The SQL condition of the rows to import, which can read every column, checked or not. "
	       "A name holding a dot or a space goes between double quotes. Leave it empty to import "
	       "all of the rows."));
	row_filter_help->setWordWrap(true);
	_error = new QLabel;
	_error->setObjectName("row_filter_error");
	_error->setWordWrap(true);
	_error->setTextInteractionFlags(Qt::TextSelectableByMouse);
	_error->setStyleSheet("color: #d0453b");
	_error->hide();

	auto* layout = new QVBoxLayout(this);
	layout->setContentsMargins(0, 0, 0, 0);
	layout->addWidget(_columns);
	layout->addWidget(PVImportWidget::section_title(tr("Rows")));
	layout->addWidget(_row_filter);
	layout->addWidget(row_filter_help);
	layout->addWidget(_error);

	connect(_columns, &PVImportColumnsWidget::changed, this, &PVImportFilterWidget::changed);

	// Once the user stops writing it, for a check that reads files.
	_check_timer.setSingleShot(true);
	_check_timer.setInterval(300);
	connect(&_check_timer, &QTimer::timeout, this, &PVImportFilterWidget::check_row_filter);
	connect(_row_filter, &QPlainTextEdit::textChanged, this, [this]() {
		_row_filter_checked = false;
		_error->clear();
		_error->hide();
		_check_timer.start();
		Q_EMIT changed();
	});
}

void PVWidgets::PVImportFilterWidget::set_columns(const std::vector<Column>& columns,
                                                  const QStringList& checked,
                                                  const QString& row_filter,
                                                  error_of_t error_of)
{
	_error_of = std::move(error_of);
	_columns->set_columns(columns, checked);
	{
		const QSignalBlocker row_filter_blocker(_row_filter);
		_row_filter->setPlainText(row_filter);
	}
	check_row_filter();
}

QStringList PVWidgets::PVImportFilterWidget::columns() const
{
	return _columns->checked();
}

QString PVWidgets::PVImportFilterWidget::row_filter() const
{
	return _row_filter->toPlainText().trimmed();
}

bool PVWidgets::PVImportFilterWidget::is_valid() const
{
	return _columns->any_checked() and _row_filter_checked and _error->text().isEmpty();
}

void PVWidgets::PVImportFilterWidget::check_row_filter()
{
	_check_timer.stop();
	const QString condition = row_filter();
	_error->setText(condition.isEmpty() or not _error_of ? QString() : _error_of(condition));
	_error->setVisible(not _error->text().isEmpty());
	_row_filter_checked = true;
	Q_EMIT changed();
}

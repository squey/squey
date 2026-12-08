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

#include <pvkernel/widgets/PVImportColumnsWidget.h>

#include <pvkernel/widgets/PVImportWidget.h>
#include <pvkernel/widgets/PVModdedIcon.h>

#include <QHBoxLayout>
#include <QHeaderView>
#include <QLabel>
#include <QLineEdit>
#include <QPushButton>
#include <QTreeWidget>
#include <QVBoxLayout>

#include <algorithm>
#include <cmath>

namespace
{

enum Field { NAME, TYPE, FILL_RATE };

} // namespace

PVWidgets::PVImportColumnsWidget::PVImportColumnsWidget(bool checkable, QWidget* parent)
    : QWidget(parent), _checkable(checkable)
{
	_search = new QLineEdit;
	_search->setPlaceholderText(tr("Search the columns"));
	_search->setClearButtonEnabled(true);

	_columns = new QTreeWidget;
	_columns->setObjectName("import_columns");
	_columns->setHeaderLabels({tr("Column"), tr("Type"), tr("Filled")});
	_columns->setRootIsDecorated(false);
	_columns->setUniformRowHeights(true);
	_columns->header()->setSectionResizeMode(NAME, QHeaderView::Stretch);
	_columns->header()->setSectionResizeMode(TYPE, QHeaderView::ResizeToContents);
	_columns->header()->setSectionResizeMode(FILL_RATE, QHeaderView::ResizeToContents);
	_count = new QLabel;

	auto* search_layout = new QHBoxLayout;
	search_layout->addWidget(_search);
	if (_checkable) {
		auto* check_all = new QPushButton(PVModdedIcon("square-check"), " " + tr("Check all"));
		auto* check_none = new QPushButton(PVModdedIcon("square"), " " + tr("Check none"));
		search_layout->addWidget(check_all);
		search_layout->addWidget(check_none);
		// On the columns shown, those the search finds.
		const auto check_shown = [this](Qt::CheckState state) {
			for (int row = 0; row < _columns->topLevelItemCount(); row++) {
				QTreeWidgetItem* item = _columns->topLevelItem(row);
				if (not item->isHidden()) {
					item->setCheckState(NAME, state);
				}
			}
		};
		connect(check_all, &QPushButton::clicked, this,
		        [check_shown] { check_shown(Qt::Checked); });
		connect(check_none, &QPushButton::clicked, this,
		        [check_shown] { check_shown(Qt::Unchecked); });
	}
	auto* layout = new QVBoxLayout(this);
	layout->setContentsMargins(0, 0, 0, 0);
	layout->addWidget(PVImportWidget::section_title(tr("Columns")));
	layout->addLayout(search_layout);
	layout->addWidget(_columns);
	layout->addWidget(_count);

	connect(_search, &QLineEdit::textChanged, this, [this](const QString& text) {
		for (int row = 0; row < _columns->topLevelItemCount(); row++) {
			QTreeWidgetItem* item = _columns->topLevelItem(row);
			item->setHidden(not item->text(NAME).contains(text, Qt::CaseInsensitive));
		}
	});
	connect(_columns, &QTreeWidget::itemChanged, this, &PVImportColumnsWidget::update_count);

	update_count();
}

void PVWidgets::PVImportColumnsWidget::set_columns(const std::vector<Column>& columns,
                                                   const QStringList& checked)
{
	{
		const QSignalBlocker blocker(_columns);
		_columns->clear();
		for (const Column& column : columns) {
			auto* item = new QTreeWidgetItem(_columns);
			item->setText(NAME, column.name);
			item->setText(TYPE, column.type);
			if (column.fill_rate) {
				item->setText(FILL_RATE, QString("%1 %").arg(std::lround(*column.fill_rate * 100)));
				item->setTextAlignment(FILL_RATE, Qt::AlignRight | Qt::AlignVCenter);
			}
			if (_checkable) {
				item->setFlags(item->flags() | Qt::ItemIsUserCheckable);
				item->setCheckState(NAME, checked.isEmpty() or checked.contains(column.name)
				                              ? Qt::Checked
				                              : Qt::Unchecked);
			}
		}
	}
	_columns->setColumnHidden(FILL_RATE, std::ranges::none_of(columns, [](const Column& column) {
		                          return column.fill_rate.has_value();
	                          }));
	_search->clear();
	update_count();
}

QStringList PVWidgets::PVImportColumnsWidget::checked() const
{
	QStringList checked;
	for (int row = 0; row < _columns->topLevelItemCount(); row++) {
		QTreeWidgetItem* item = _columns->topLevelItem(row);
		if (not _checkable or item->checkState(NAME) == Qt::Checked) {
			checked << item->text(NAME);
		}
	}
	return checked.size() == _columns->topLevelItemCount() ? QStringList() : checked;
}

bool PVWidgets::PVImportColumnsWidget::any_checked() const
{
	for (int row = 0; row < _columns->topLevelItemCount(); row++) {
		if (not _checkable or _columns->topLevelItem(row)->checkState(NAME) == Qt::Checked) {
			return true;
		}
	}
	return false;
}

void PVWidgets::PVImportColumnsWidget::update_count()
{
	const int count = _columns->topLevelItemCount();
	if (_checkable) {
		int checked = 0;
		for (int row = 0; row < count; row++) {
			checked += _columns->topLevelItem(row)->checkState(NAME) == Qt::Checked;
		}
		_count->setText(tr("%1 of %2 columns checked").arg(checked).arg(count));
	} else {
		_count->setText(count == 1 ? tr("1 column") : tr("%1 columns").arg(count));
	}
	Q_EMIT changed();
}

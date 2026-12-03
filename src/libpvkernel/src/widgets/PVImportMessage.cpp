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

#include <pvkernel/widgets/PVImportMessage.h>

#include <pvkernel/widgets/PVStatusIcon.h>

#include <QHBoxLayout>
#include <QLabel>
#include <QPushButton>
#include <QStyle>

namespace
{

using Severity = PVWidgets::PVImportWidget::Severity;

/** The icon of @p severity: the triangle the settings warn with, else that of the style. */
QIcon icon_of(Severity severity, QWidget const* widget)
{
	switch (severity) {
	case Severity::information:
		return widget->style()->standardIcon(QStyle::SP_MessageBoxInformation, nullptr, widget);
	case Severity::warning:
		return PVWidgets::PVStatusIcon(PVWidgets::PVStatusIcon::status::warning);
	case Severity::critical:
		break;
	}
	return widget->style()->standardIcon(QStyle::SP_MessageBoxCritical, nullptr, widget);
}

/** For the theme to tell messages apart. */
const char* name_of(Severity severity)
{
	switch (severity) {
	case Severity::information:
		return "information";
	case Severity::warning:
		return "warning";
	case Severity::critical:
		break;
	}
	return "critical";
}

} // namespace

PVWidgets::PVImportMessage::PVImportMessage(PVImportWidget::Severity severity,
                                            QString const& text,
                                            QWidget* parent)
    : QFrame(parent), _label(new QLabel(text)), _layout(new QHBoxLayout(this))
{
	setObjectName("import_message");
	setProperty("severity", name_of(severity));
	setFrameShape(QFrame::StyledPanel);
	auto* icon = new QLabel;
	const int size = style()->pixelMetric(QStyle::PM_MessageBoxIconSize, nullptr, this);
	icon->setPixmap(icon_of(severity, this).pixmap(size, size));
	_label->setWordWrap(true);
	_label->setTextInteractionFlags(Qt::TextSelectableByMouse);
	_layout->addWidget(icon, 0, Qt::AlignTop);
	_layout->addWidget(_label, 1);
}

void PVWidgets::PVImportMessage::add_button(QPushButton* button)
{
	_layout->addWidget(button, 0, Qt::AlignTop);
}

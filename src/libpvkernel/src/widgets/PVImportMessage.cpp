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

#include <QHBoxLayout>
#include <QLabel>
#include <QPushButton>
#include <QStyle>

namespace
{

using Severity = PVWidgets::PVImportWidget::Severity;

QStyle::StandardPixmap pixmap_of(Severity severity)
{
	switch (severity) {
	case Severity::information:
		return QStyle::SP_MessageBoxInformation;
	case Severity::warning:
		return QStyle::SP_MessageBoxWarning;
	case Severity::critical:
		break;
	}
	return QStyle::SP_MessageBoxCritical;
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
	icon->setPixmap(style()->standardIcon(pixmap_of(severity), nullptr, this).pixmap(size, size));
	_label->setWordWrap(true);
	_label->setTextInteractionFlags(Qt::TextSelectableByMouse);
	_layout->addWidget(icon, 0, Qt::AlignTop);
	_layout->addWidget(_label, 1);
}

void PVWidgets::PVImportMessage::add_button(QPushButton* button)
{
	_layout->addWidget(button, 0, Qt::AlignTop);
}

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

#ifndef __PVWIDGETS_PVIMPORTMESSAGE_H__
#define __PVWIDGETS_PVIMPORTMESSAGE_H__

#include <pvkernel/export.h>
#include <pvkernel/widgets/PVImportWidget.h>

#include <QFrame>

class QHBoxLayout;
class QLabel;
class QPushButton;

namespace PVWidgets
{

/**
 * What the import page tells the user: the icon of its severity, its text, and the buttons of
 * what may be done about it, in a frame the theme colors after its severity.
 */
class PVKERNEL_EXPORT PVImportMessage : public QFrame
{
  public:
	PVImportMessage(PVImportWidget::Severity severity,
	                QString const& text,
	                QWidget* parent = nullptr);

  public:
	QLabel* label() const { return _label; }

	/** Puts @p button after the text, and the others before it. */
	void add_button(QPushButton* button);

  private:
	QLabel* _label;
	QHBoxLayout* _layout;
};

} // namespace PVWidgets

#endif // __PVWIDGETS_PVIMPORTMESSAGE_H__

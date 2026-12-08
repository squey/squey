/* * MIT License
 *
 * © ESI Group, 2015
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

#ifndef __PVGUIQT_PVVIEWDISPLAY_H__
#define __PVGUIQT_PVVIEWDISPLAY_H__

#include <QAction>
#include <QCloseEvent>
#include <QContextMenuEvent>
#include <QDockWidget>
#include <QEvent>
#include <QList>
#include <QFocusEvent>
#include <QSignalMapper>

#include <pvbase/types.h>

#include <sigc++/sigc++.h>

#include <functional>

class QString;
class QPoint;
class QWidget;

namespace Squey
{
class PVView;
} // namespace Squey

namespace PVGuiQt
{

class PVWorkspaceBase;
class PVSourceWorkspace;
class PVDockWidgetTitleBar;

/**
 * \class PVViewDisplay
 *
 * \note This class is a dockable wrapper for graphical view representations.
 */
class PVViewDisplay : public QDockWidget, public sigc::trackable
{
	Q_OBJECT;

	friend PVWorkspaceBase;
	friend PVSourceWorkspace;

	enum EState { HIDDEN, CAN_MAXIMIZE, CAN_RESTORE };

  public:
	/*! \brief Call Squey::PVRoot::select_view through the Hive.
	 * This is called by the application level events filter DisplaysFocusInEventFilter on
	 * PVViewDisplay QEvent::FocusIn events.
	 */
	void set_current_view();

  public:
	Squey::PVView* get_view() { return _view; }
	void set_view(Squey::PVView* view) { _view = view; }

	bool has_help_page() const { return _has_help_page; }
	void set_help_page_visible(bool visible);

	PVGuiQt::PVDockWidgetTitleBar* titlebar_widget();
	void setWindowTitle(const QString& window_title);

	/*! \brief Close the display, or float it.
	 *
	 *  Qt lets neither happen to the central display of a workspace: it hands its
	 *  place over first, see PVWorkspaceBase::vacate_central_display().
	 */
	void close_display();
	void toggle_floating();

  protected:

	/*! \brief Create the view display right click menu.
	 */
	void contextMenuEvent(QContextMenuEvent* event) override;

  private Q_SLOTS:
	void restore();

	/*! \brief Maximize a view display on a given screen.
	 */
	void maximize_on_screen(QScreen* screen);

  Q_SIGNALS:
	/*! \brief Signal emited when the display is moved in order to detected a potential tab change.
	 */
	void try_automatic_tab_switch();

  private:
	/*! \brief Creates a view display.
	 *  \param[in] view The underlying PVView.
	 *  \param[in] view_widget The widget displayed by the dock widget.
	 *  \param[in] can_be_central_widget Specifies if the display can be set as central display.
	 *  \param[in] delete_on_close Specifies if the display is deleted when closed.
	 *  \param[in] workspace The parent workspace.
	 *
	 *  \note this constructor is intended to be called only by PVWorkspace, hence the private
	 *visibility.
	 */
	PVViewDisplay(Squey::PVView* view,
	              QWidget* view_widget,
	              bool can_be_central_widget,
	              bool delete_on_close,
	              bool has_help_page,
	              PVWorkspaceBase* parent);

  private:
	Squey::PVView* _view;
	QString _name;
	PVWorkspaceBase* _workspace;
	QPoint _press_pt;
	bool _can_be_central_widget;
	bool _has_help_page;

	int _width;
	int _height;
	int _x;
	int _y;
	EState _state = HIDDEN;
};
} // namespace PVGuiQt

#endif // #ifndef __PVGUIQT_PVVIEWDISPLAY_H__

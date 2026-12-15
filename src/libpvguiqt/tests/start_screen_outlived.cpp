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
//

// Each start screen measures its recent items with the font of its own lists.
//
// Several main windows, so several start screens, may exist at once, and any of them may go
// first: when loading an investigation fails, its new window is deleted. The recent items of
// another start screen must not depend on it.

#include <pvkernel/core/PVRecentItemsManager.h>
#include <pvkernel/core/squey_assert.h>

#include <pvguiqt/PVStartScreenWidget.h>

#include <QApplication>
#include <QDir>
#include <QFile>
#include <QLabel>
#include <QListWidget>

#include <initializer_list>
#include <memory>

#include "test-env.h"

namespace
{

// A path a list shows whole in its default font, but shortens in a font as large as this, where
// the platform has fonts to measure it with.
constexpr int LARGE_PIXEL_SIZE = 200;

// The executable and libpvguiqt may each have their own PVRecentItemsManager under Windows, which
// only exports the symbols of the libraries through --export-all-symbols. The start screens may
// not hear of the item added here, so they are refreshed explicitly. Each manager drops the
// missing files when it is built, so the format exists, under a relative path short enough for
// the default font.
QString add_recent_format(QString const& name,
                          std::initializer_list<PVGuiQt::PVStartScreenWidget*> start_screens)
{
	const QString dir = "outlived/r/f";
	PV_ASSERT_VALID(QDir().mkpath(dir), "directory", dir.toStdString(), "made", "not");
	const QString path = dir + "/" + name;
	QFile file(path);
	PV_ASSERT_VALID(file.open(QIODevice::WriteOnly), "format", path.toStdString(), "made", "not");
	file.close();

	PVCore::PVRecentItemsManager::get().add<PVCore::Category::USED_FORMATS>(path);
	for (auto* start_screen : start_screens) {
		start_screen->refresh_all_recent_items();
	}
	return path;
}

void enlarge_lists_font(PVGuiQt::PVStartScreenWidget& start_screen)
{
	for (auto* list : start_screen.findChildren<QListWidget*>()) {
		QFont font = list->font();
		font.setPixelSize(LARGE_PIXEL_SIZE);
		list->setFont(font);
	}
}

// The text that shows the recent item of the path.
QString shown_text(PVGuiQt::PVStartScreenWidget const& start_screen, QString const& path)
{
	for (auto* label : start_screen.findChildren<QLabel*>()) {
		if (label->toolTip() == path) {
			return label->text();
		}
	}
	return {};
}

void check_shown_whole(PVGuiQt::PVStartScreenWidget const& start_screen, QString const& path)
{
	const QString text = shown_text(start_screen, path);
	PV_ASSERT_VALID(text.contains(path), "recent format", path.toStdString(), "shown as",
	                text.toStdString());
}

} // namespace

int main(int argc, char** argv)
{
	init_env();
	QApplication app(argc, argv);

	PVGuiQt::PVStartScreenWidget first;
	auto second = std::make_unique<PVGuiQt::PVStartScreenWidget>();
	enlarge_lists_font(*second);

	const QString path = add_recent_format("a.format", {&first, second.get()});
	PV_ASSERT_VALID(not shown_text(*second, path).isEmpty(), "recent format", path.toStdString(),
	                "shown", "nowhere");
	check_shown_whole(first, path);

	second.reset();
	const QString other_path = add_recent_format("b.format", {&first});
	check_shown_whole(first, other_path);

	QDir("outlived").removeRecursively();

	return 0;
}

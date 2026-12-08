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

// The scatter thumbnails gallery ranks a pair with an axis of two values at most -- a flag --
// after every other pair, however strong its correlation: its thumbnail is a few points in the
// corners, or lines along the edges, and would otherwise lead the gallery looking empty.

#include <pvkernel/core/squey_assert.h>

#include <pvparallelview/PVScatterThumbnailsModel.h>

#include <squey/PVView.h>

#include <QApplication>
#include <QTemporaryDir>
#include <QTest>

#include <fstream>
#include <string>
#include <utility>
#include <vector>

#include "common.h"

namespace
{

// Two measures, correlated but not exactly; two flags, each the opposite of the other; and a
// column of three values, which is no flag.
enum Column { MEASURE, NOISY, ON, OFF, CYCLE, COLUMN_COUNT };

struct Ranked {
	int x;
	int y;
	double correlation;
	double rank;

	bool has_flag() const { return x == ON or x == OFF or y == ON or y == OFF; }
};

} // namespace

int main(int argc, char** argv)
{
	QTemporaryDir dir;
	PV_ASSERT_VALID(dir.isValid());
	const std::string csv = dir.filePath("flags.csv").toStdString();
	const std::string format = dir.filePath("flags.csv.format").toStdString();
	{
		std::ofstream out(csv);
		for (int row = 0; row < 200; row++) {
			const bool late = row >= 100;
			out << row << ',' << row + 30 * (row % 5) << ',' << int(late) << ',' << int(not late)
			    << ',' << row % 3 << '\n';
		}
		std::ofstream out_format(format);
		out_format << "<?xml version='1.0' encoding='UTF-8'?>\n<!DOCTYPE PVParamXml>\n"
		              "<param version=\"11\" first_line=\"0\">\n"
		              " <splitter type=\"csv\" sep=\",\">\n";
		for (int col = 0; col < COLUMN_COUNT; col++) {
			out_format << "  <field><axis name=\"c" << col
			           << "\" type=\"number_uint32\"/></field>\n";
		}
		out_format << " </splitter>\n</param>\n";
	}

	pvtest::TestEnv env(csv, format, 1, pvtest::ProcessUntil::View);
	Squey::PVView* view = env.root.get_children<Squey::PVView>().front();

	// After TestEnv, which runs an application of its own while it builds.
	if (qEnvironmentVariableIsEmpty("QT_QPA_PLATFORM")) {
		qputenv("QT_QPA_PLATFORM", "offscreen");
	}
	QApplication app(argc, argv);

	PVParallelView::PVScatterThumbnailsModel model(*view);
	model.compute_correlations();
	PV_ASSERT_VALID(QTest::qWaitFor([&]() { return model.has_correlations(); }, 10000));

	std::vector<Ranked> pairs;
	for (int row = 0; row < model.rowCount(); row++) {
		const auto [x, y] = model.axes_at(row);
		const QModelIndex index = model.index(row);
		pairs.push_back(
		    {int(x.value()), int(y.value()),
		     model.data(index, PVParallelView::PVScatterThumbnailsModel::CorrelationRole)
		         .toDouble(),
		     model.data(index, PVParallelView::PVScatterThumbnailsModel::RankRole).toDouble()});
	}
	PV_VALID(pairs.size(), size_t(COLUMN_COUNT * (COLUMN_COUNT - 1) / 2));

	const auto find = [&](int a, int b) {
		for (Ranked const& pair : pairs) {
			if ((pair.x == a and pair.y == b) or (pair.x == b and pair.y == a)) {
				return pair;
			}
		}
		PV_ASSERT_VALID(false, "a", a, "b", b);
		return Ranked{};
	};

	// The flags are each other's exact opposite: no pair correlates better, and the score
	// still says so.
	const Ranked flags = find(ON, OFF);
	const Ranked measures = find(MEASURE, NOISY);
	PV_ASSERT_VALID(flags.correlation > 0.99, "correlation", flags.correlation);
	PV_ASSERT_VALID(measures.correlation < flags.correlation, "measures", measures.correlation);

	// Yet every pair with a flag comes after every pair without, the one with the column of
	// three values included.
	for (Ranked const& flagged : pairs) {
		if (not flagged.has_flag()) {
			continue;
		}
		for (Ranked const& plain : pairs) {
			if (plain.has_flag()) {
				continue;
			}
			PV_ASSERT_VALID(flagged.rank < plain.rank, "flagged x", flagged.x, "flagged y",
			                flagged.y, "plain x", plain.x, "plain y", plain.y);
		}
	}

	// Among themselves, the pairs with a flag keep the order of their correlations.
	const Ranked measure_flag = find(MEASURE, ON);
	PV_ASSERT_VALID(measure_flag.correlation < flags.correlation, "correlation",
	                measure_flag.correlation);
	PV_ASSERT_VALID(measure_flag.rank < flags.rank, "rank", measure_flag.rank);

	return 0;
}

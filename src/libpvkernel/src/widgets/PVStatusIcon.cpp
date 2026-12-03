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

#include <pvkernel/widgets/PVStatusIcon.h>

#include <QIconEngine>
#include <QPainter>
#include <QPainterPath>

#include <algorithm>

namespace
{

class status_icon_engine : public QIconEngine
{
  public:
	using status = PVWidgets::PVStatusIcon::status;

	explicit status_icon_engine(status shown) : _shown(shown) {}

	QIconEngine* clone() const override { return new status_icon_engine(*this); }

	void paint(QPainter* painter, QRect const& rect, QIcon::Mode mode, QIcon::State state) override
	{
		painter->drawPixmap(
		    rect, scaledPixmap(rect.size(), mode, state, painter->device()->devicePixelRatioF()));
	}

	QPixmap pixmap(QSize const& size, QIcon::Mode mode, QIcon::State state) override
	{
		return scaledPixmap(size, mode, state, 1);
	}

	QPixmap scaledPixmap(QSize const& size, QIcon::Mode mode, QIcon::State, qreal scale) override
	{
		QPixmap pixmap(size * scale);
		pixmap.setDevicePixelRatio(scale);
		pixmap.fill(Qt::transparent);
		QPainter painter(&pixmap);
		painter.setRenderHint(QPainter::Antialiasing);
		if (mode == QIcon::Disabled) {
			painter.setOpacity(0.4);
		}
		// On a grid of 16 by 16, in the middle of the pixmap.
		const qreal side = std::min(size.width(), size.height());
		painter.translate((size.width() - side) / 2, (size.height() - side) / 2);
		painter.scale(side / 16, side / 16);

		switch (_shown) {
		case status::check:
			painter.setPen(Qt::NoPen);
			painter.setBrush(QColor(0x2e, 0xa0, 0x43));
			painter.drawEllipse(QRectF(0.5, 0.5, 15, 15));
			painter.setPen(QPen(Qt::white, 2, Qt::SolidLine, Qt::RoundCap, Qt::RoundJoin));
			painter.setBrush(Qt::NoBrush);
			painter.drawPolyline(QPolygonF{{4.5, 8.3}, {7, 10.8}, {11.5, 5.6}});
			break;
		case status::warning: {
			const QColor orange(0xf0, 0x88, 0x00);
			QPainterPath triangle;
			triangle.moveTo(8, 1.5);
			triangle.lineTo(15, 14.5);
			triangle.lineTo(1, 14.5);
			triangle.closeSubpath();
			// The width of the pen rounds the corners.
			painter.setPen(QPen(orange, 1.5, Qt::SolidLine, Qt::RoundCap, Qt::RoundJoin));
			painter.setBrush(orange);
			painter.drawPath(triangle);
			painter.setPen(Qt::NoPen);
			painter.setBrush(QColor(0x20, 0x20, 0x20));
			painter.drawRoundedRect(QRectF(7.15, 5.2, 1.7, 5.3), 0.85, 0.85);
			painter.drawEllipse(QRectF(7.15, 11.4, 1.7, 1.7));
			break;
		}
		case status::cross:
			painter.setPen(Qt::NoPen);
			painter.setBrush(QColor(0xda, 0x36, 0x33));
			painter.drawEllipse(QRectF(0.5, 0.5, 15, 15));
			painter.setPen(QPen(Qt::white, 2, Qt::SolidLine, Qt::RoundCap));
			painter.drawLine(QPointF(5.2, 5.2), QPointF(10.8, 10.8));
			painter.drawLine(QPointF(10.8, 5.2), QPointF(5.2, 10.8));
			break;
		}
		return pixmap;
	}

  private:
	status _shown;
};

} // namespace

PVWidgets::PVStatusIcon::PVStatusIcon(status shown) : QIcon(new status_icon_engine(shown)) {}

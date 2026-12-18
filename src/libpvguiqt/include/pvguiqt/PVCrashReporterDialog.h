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

#ifndef __PVGUIQT_PVCRASHREPORTER_H__
#define __PVGUIQT_PVCRASHREPORTER_H__

#include <pvkernel/core/PVCrashReportSender.h>
#include <pvkernel/core/segfault_handler.h>
#include <pvbase/general.h>

#include <QDialog>
#include <QDialogButtonBox>
#include <QVBoxLayout>
#include <QPushButton>
#include <QLabel>
#include <QStyle>
#include <QApplication>
#include <QIcon>
#include <QPixmap>
#include <QMessageBox>

namespace PVGuiQt
{

class PVCrashReporterDialog : public QDialog
{
  public:
	PVCrashReporterDialog(const std::string& minidump_path) : _minidump_path(minidump_path)
	{
		setWindowTitle("Crash Reporter");

		QPushButton* send_report = new QPushButton("Send crash report");
		QPushButton* cancel = new QPushButton("Don't send");

		QDialogButtonBox* button_box = new QDialogButtonBox();
		button_box->addButton(send_report, QDialogButtonBox::AcceptRole);
		button_box->addButton(cancel, QDialogButtonBox::RejectRole);

		connect(button_box, &QDialogButtonBox::accepted, this, &PVCrashReporterDialog::send_crash);
		connect(button_box, &QDialogButtonBox::rejected, this, &QDialog::reject);
		// Hooked on the dialog rather than on the button, so that closing the
		// window or pressing Escape counts as a refusal too. Otherwise the report
		// stays in the database without ever being offered again, since only the
		// most recent one is: it would pile up silently until Crashpad prunes it.
		connect(this, &QDialog::rejected, this, &PVCrashReporterDialog::decline_crash);

		QVBoxLayout* main_layout = new QVBoxLayout(this);

		QLabel* text = new QLabel(QString(
		    "<b>The program has crashed and we apologize for the inconvenience.</b><br/><br/>"
		    "Please send us the crash report so we can diagnose and fix the problem.<br/>"
		    "We will treat this report as confidential and only to improve this "
		    "software.<br/><br/>%1").arg("The generated crash report is locally stored at the following path : <br/>" +
			QString::fromStdString(minidump_path)+ "<br/><br/>"));
		QHBoxLayout* text_layout = new QHBoxLayout();
		QLabel* icon_label = new QLabel();
		QPixmap pixmap = QApplication::style()
		                     ->standardIcon(QStyle::SP_MessageBoxCritical)
		                     .pixmap(QSize(32, 32));
		icon_label->setPixmap(pixmap);
		text_layout->addWidget(icon_label);
		text_layout->addWidget(text);

		main_layout->addLayout(text_layout);

		main_layout->addWidget(button_box);
		setLayout(main_layout);
	}

  private:
	void send_crash()
	{
		std::string version = crash_report_version(_minidump_path);
		if (version.empty()) {
			version = SQUEY_CURRENT_VERSION_STR;
		}
		std::string error_details;
		int ret = PVCore::PVCrashReportSender::send(_minidump_path, version, &error_details);
		if (ret == 413) { // Payload Too Large
			QMessageBox::critical(this, "Error sending crash report",
			                      "The crash report size exceeded the server accepted "
			                      "size.<br>Please, send it by file sharing.");
		} else if (ret != 0) {
			// What actually went wrong is shown: a bare status code leaves the
			// user with nothing to act on, and a failed upload used to be
			// reported as a success.
			QMessageBox::critical(
			    this, "Error sending crash report",
			    QString("The crash report could not be sent.<br/><br/>%1<br/><br/>"
			            "It is kept and will be offered again the next time Squey starts.")
			        .arg(QString::fromStdString(error_details)));
		} else {
			// Only a report that made it to the server is dropped: one that could
			// not be sent is offered again on the next start-up.
			discard_crash_report(_minidump_path);
			QMessageBox::information(this, "Crash report sent with success",
			                         "Your crash report was properly sent.<br/>"
			                         "Thank you for your support, we will do our best to fix this "
			                         "problem as soon as possible.");
		}

		accept();
	}

	void decline_crash()
	{
		// Dropped as well, otherwise a declined report would be offered on every
		// start-up.
		discard_crash_report(_minidump_path);
	}

  private:
	std::string _minidump_path;
};
} // namespace PVGuiQt

#endif // __PVGUIQT_PVCRASHREPORTER_H__

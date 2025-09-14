import sys
import os
import warnings
from PyQt6 import QtCore, QtGui, QtWidgets
import torch
import cv2
import numpy as np
from models.generator import SharpGCE
from fpdf import FPDF
from datetime import datetime
import tempfile
import shutil
from fpdf.fonts import FontFace

# 配置初始化
os.environ['QT_MAC_WANTS_LAYER'] = '1'
warnings.filterwarnings("ignore", category=UserWarning)
torch.backends.cudnn.benchmark = True


class ResultWindow(QtWidgets.QMainWindow):
    """结果展示窗口"""

    def __init__(self, early_img, late_img, counterfactual_img, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Hysterosalpingography Interpretive Report")
        self.setMinimumSize(900, 700)

        # 主控件
        central_widget = QtWidgets.QWidget()
        self.setCentralWidget(central_widget)
        main_layout = QtWidgets.QVBoxLayout(central_widget)

        # 图像对比区域
        self.setup_image_section(main_layout, early_img, late_img, counterfactual_img)

        # 诊断报告区域
        self.setup_report_section(main_layout, late_img, counterfactual_img)

        # 操作按钮
        self.setup_action_buttons(main_layout)

    def setup_image_section(self, layout, early, late, cf):
        """设置图像对比区域"""
        group_box = QtWidgets.QGroupBox("Image Contrastive Analysis")
        grid = QtWidgets.QGridLayout()

        # 早期图像
        lbl_early = self.create_image_label(early, "early-phase non-contrast images")
        lbl_early.setObjectName("earlyGroup")
        grid.addWidget(lbl_early, 0, 0)

        # 晚期图像
        lbl_late = self.create_image_label(late, "advanced-stage real images")
        lbl_late.setObjectName("lateGroup")
        grid.addWidget(lbl_late, 0, 1)

        # 反事实图像
        lbl_cf = self.create_image_label(cf, "Generate Counterfactual Image")
        lbl_cf.setObjectName("cfGroup")
        grid.addWidget(lbl_cf, 0, 2)

        # 差异热力图
        diff = torch.abs(late - cf)
        lbl_diff = self.create_heatmap_label(diff, "Differential Heatmap")
        lbl_diff.setObjectName("diffGroup")
        grid.addWidget(lbl_diff, 1, 1)

        group_box.setLayout(grid)
        layout.addWidget(group_box)

    def create_image_label(self, tensor, title):
        """创建带标题的图像标签"""
        group = QtWidgets.QGroupBox(title)
        layout = QtWidgets.QVBoxLayout()

        label = QtWidgets.QLabel()
        label.setObjectName("imageLabel")
        label.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
        label.setPixmap(self.tensor_to_pixmap(tensor, 250))

        layout.addWidget(label)
        group.setLayout(layout)
        return group

    def create_heatmap_label(self, tensor, title):
        """创建热力图标签"""
        group = QtWidgets.QGroupBox(title)
        layout = QtWidgets.QVBoxLayout()

        label = QtWidgets.QLabel()
        label.setObjectName("heatmapLabel")
        label.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)

        # 生成彩色热力图
        array = tensor.squeeze().cpu().numpy()
        array = (array - array.min()) / (array.max() - array.min())
        heatmap = cv2.applyColorMap((array * 255).astype(np.uint8), cv2.COLORMAP_JET)

        # 转换为QPixmap
        height, width, _ = heatmap.shape
        bytes_per_line = 3 * width
        qimage = QtGui.QImage(heatmap.data, width, height, bytes_per_line, QtGui.QImage.Format.Format_BGR888)
        pixmap = QtGui.QPixmap.fromImage(qimage).scaled(
            250, 250,
            QtCore.Qt.AspectRatioMode.KeepAspectRatio,
            QtCore.Qt.TransformationMode.SmoothTransformation
        )

        label.setPixmap(pixmap)
        layout.addWidget(label)
        group.setLayout(layout)
        return group

    def tensor_to_pixmap(self, tensor, size):
        """将Tensor转换为QPixmap"""
        array = tensor.squeeze().mul(255).byte().cpu().numpy()
        height, width = array.shape
        qimage = QtGui.QImage(array.data, width, height, width, QtGui.QImage.Format.Format_Grayscale8)
        return QtGui.QPixmap.fromImage(qimage).scaled(
            size, size,
            QtCore.Qt.AspectRatioMode.KeepAspectRatio,
            QtCore.Qt.TransformationMode.SmoothTransformation
        )

    def setup_report_section(self, layout, late, cf):
        """设置诊断报告区域"""
        group = QtWidgets.QGroupBox("Diagnostic Recommendations")
        vbox = QtWidgets.QVBoxLayout()

        # 计算阻塞概率
        diff = torch.abs(late - cf)
        prob = diff.mean().item()

        # 生成报告文本
        text_edit = QtWidgets.QTextEdit()
        text_edit.setObjectName("diagnosisText")
        text_edit.setReadOnly(True)
        text_edit.setStyleSheet("font-size: 12pt; font-family: Arial;")

        if prob > 0.3:
            text = f"""【High Risk Warning - Blocking probability {prob:.1%}】

Imaging Findings：
• Segmental non-visualization of fallopian tube
• Restricted diffusion of contrast medium
• Visible stricture

Clinical Recommendations：
1. Repeat HSG for confirmation is recommended
2. Indications for laparoscopy
3. Fallopian tube recanalization should be considered"""
        else:
            text = f"""【Reference Interval - probability of patency {1 - prob:.1%}】

Imaging Findings：
• Visualization of the entire fallopian tube
• Good dispersion of contrast agent
• No significant stenosis

Clinical Recommendations：
1. Routine fertility assessment
2. Re-examination after 6 months"""

        text_edit.setText(text)
        vbox.addWidget(text_edit)
        group.setLayout(vbox)
        layout.addWidget(group)

    def setup_action_buttons(self, layout):
        """设置操作按钮"""
        hbox = QtWidgets.QHBoxLayout()

        btn_pdf = QtWidgets.QPushButton("Generate reports")
        btn_pdf.setIcon(self.style().standardIcon(QtWidgets.QStyle.StandardPixmap.SP_FileIcon))
        btn_pdf.clicked.connect(self.generate_report)

        btn_close = QtWidgets.QPushButton("Close")
        btn_close.setIcon(self.style().standardIcon(QtWidgets.QStyle.StandardPixmap.SP_DialogCloseButton))
        btn_close.clicked.connect(self.close)

        hbox.addWidget(btn_pdf)
        hbox.addStretch()
        hbox.addWidget(btn_close)
        layout.addLayout(hbox)

    def generate_report(self):
        """生成PDF报告功能"""
        try:
            # 创建临时目录保存图像
            temp_dir = tempfile.mkdtemp()

            # 获取当前窗口中的图像
            early_group = self.findChild(QtWidgets.QGroupBox, "earlyGroup")
            late_group = self.findChild(QtWidgets.QGroupBox, "lateGroup")
            cf_group = self.findChild(QtWidgets.QGroupBox, "cfGroup")
            diff_group = self.findChild(QtWidgets.QGroupBox, "diffGroup")

            if None in [early_group, late_group, cf_group, diff_group]:
                raise ValueError("Unable to find the image control")

            early_img = self.tensor_to_array(early_group.findChild(QtWidgets.QLabel, "imageLabel").pixmap())
            late_img = self.tensor_to_array(late_group.findChild(QtWidgets.QLabel, "imageLabel").pixmap())
            cf_img = self.tensor_to_array(cf_group.findChild(QtWidgets.QLabel, "imageLabel").pixmap())
            diff_img = self.heatmap_to_array(diff_group.findChild(QtWidgets.QLabel, "heatmapLabel").pixmap())

            # 创建PDF对象
            pdf = FPDF()
            pdf.add_page()
            pdf.set_auto_page_break(auto=True, margin=15)

            # 设置中文字体 - 使用fpdf2内置的字体
            pdf.add_font('NotoSansSC', '', 'NotoSansSC-Regular.ttf', uni=True)
            pdf.add_font('NotoSansSC', 'B', 'NotoSansSC-Bold.ttf', uni=True)
            pdf.set_font('NotoSansSC', '', 10)

            # 设置标题
            pdf.set_font('NotoSansSC', 'B', 16)
            pdf.cell(0, 10, 'Hysterosalpingography Analysis Report', 0, 1, 'C')
            pdf.ln(5)

            # 添加日期和时间
            pdf.set_font('NotoSansSC', '', 10)
            pdf.cell(0, 10, f"Report Generation Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}", 0, 1, 'R')
            pdf.ln(10)

            # 添加患者信息部分
            pdf.set_font('NotoSansSC', 'B', 12)
            pdf.cell(0, 10, 'Patient Basic Information', 0, 1)
            pdf.set_font('NotoSansSC', '', 10)
            pdf.cell(0, 6, 'Name: ___________________', 0, 1)
            pdf.cell(0, 6, 'Age: ___________________', 0, 1)
            pdf.cell(0, 6, 'Gender: □male □female', 0, 1)
            pdf.cell(0, 6, 'Case Number: ___________________', 0, 1)
            pdf.ln(10)

            # 保存图像到临时文件
            early_path = os.path.join(temp_dir, 'early.png')
            late_path = os.path.join(temp_dir, 'late.png')
            cf_path = os.path.join(temp_dir, 'cf.png')
            diff_path = os.path.join(temp_dir, 'diff.png')

            cv2.imwrite(early_path, early_img)
            cv2.imwrite(late_path, late_img)
            cv2.imwrite(cf_path, cf_img)
            cv2.imwrite(diff_path, diff_img)

            # 添加图像到PDF
            pdf.set_font('NotoSansSC', '', 10)
            pdf.cell(95, 10, 'Initial Visualization Image', 0, 0, 'C')
            pdf.cell(95, 10, 'Diffusion-weighted Image', 0, 1, 'C')
            pdf.image(early_path, x=10, y=pdf.get_y(), w=90)
            pdf.image(late_path, x=110, y=pdf.get_y(), w=90)
            pdf.ln(70)
            pdf.cell(0, 20, '', 0, 1)  # 空行
            pdf.cell(95, 10, 'Generate Counterfactual Image', 0, 0, 'C')
            pdf.cell(95, 10, 'Difference Heatmap', 0, 1, 'C')
            pdf.image(cf_path, x=10, y=pdf.get_y(), w=90)
            pdf.image(diff_path, x=110, y=pdf.get_y(), w=90)
            pdf.ln(70)
            pdf.cell(0, 20, '', 0, 1)  # 空行
            # 添加分析结果部分
            pdf.set_font('NotoSansSC', 'B', 12)
            pdf.cell(0, 10, 'Diagnostic Conclusion', 0, 1)

            # 获取诊断文本
            text_edit = self.findChild(QtWidgets.QTextEdit, "diagnosisText")
            if text_edit:
                diagnosis_text = text_edit.toPlainText()
                pdf.set_font('NotoSansSC', '', 10)
                pdf.multi_cell(0, 6, diagnosis_text)
                pdf.ln(10)

            # 添加医生签名部分
            pdf.set_font('NotoSansSC', '', 10)
            pdf.cell(0, 10, 'Radiologist: ___________________', 0, 1, 'R')
            pdf.cell(0, 5, 'Date of Signature: ___________________', 0, 1, 'R')
            pdf.ln(10)

            # 添加免责声明
            pdf.set_font('NotoSansSC', '', 8)
            pdf.multi_cell(0, 5,
                           "Note: This report was generated with AI assistance and is intended for clinical reference only. It does not serve as the basis for final diagnosis."
                           "Imaging findings must be comprehensively interpreted in conjunction with clinical manifestations and other examination results. Consult a qualified physician for clarification.")

            # 保存PDF文件
            save_path, _ = QtWidgets.QFileDialog.getSaveFileName(
                self,
                "Save report",
                f"Hysterosalpingography report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pdf",
                "PDF files (*.pdf)"
            )

            if save_path:
                pdf.output(save_path)
                QtWidgets.QMessageBox.information(
                    self,
                    "Report generated successfully",
                    f"PDF report has been saved to:\n{save_path}"
                )

                # 自动打开PDF
                try:
                    if sys.platform == 'win32':
                        os.startfile(save_path)
                    elif sys.platform == 'darwin':
                        import subprocess
                        subprocess.call(['open', save_path])
                    else:
                        import subprocess
                        subprocess.call(['xdg-open', save_path])
                except Exception as e:
                    print(f"Failed to open PDF: {str(e)}")

        except Exception as e:
            QtWidgets.QMessageBox.critical(
                self,
                "Report generation error",
                f"Error occurred while generating PDF report:\n{str(e)}"
            )
        finally:
            # 清理临时文件
            try:
                shutil.rmtree(temp_dir)
            except:
                pass

    def tensor_to_array(self, pixmap):
        """将QPixmap转换为OpenCV图像"""
        qimage = pixmap.toImage()
        width, height = qimage.width(), qimage.height()
        ptr = qimage.bits()
        ptr.setsize(qimage.sizeInBytes())
        arr = np.array(ptr).reshape(height, width, 4)  # RGBA格式
        return cv2.cvtColor(arr, cv2.COLOR_RGBA2GRAY)

    def heatmap_to_array(self, pixmap):
        """将热力图QPixmap转换为OpenCV图像"""
        qimage = pixmap.toImage()
        width, height = qimage.width(), qimage.height()
        ptr = qimage.bits()
        ptr.setsize(qimage.sizeInBytes())
        arr = np.array(ptr).reshape(height, width, 4)  # RGBA格式
        return cv2.cvtColor(arr, cv2.COLOR_RGBA2BGR)


class MedicalApp(QtWidgets.QMainWindow):
    """主应用程序类"""

    def __init__(self):
        super().__init__()
        self.init_ui()
        self.init_model()
        self.setup_window_resize_handler()

    def init_ui(self):
        """初始化用户界面"""
        from gui.tool import Ui_MainWindow
        self.ui = Ui_MainWindow()
        self.ui.setupUi(self)
        self.store_original_sizes()
        self.setup_connections()
        self.setWindowTitle("Hysterosalpingography Analysis System")
        self.statusBar().showMessage("Ready", 3000)
        self.installEventFilter(self)

    def setup_connections(self):
        """设置信号槽连接"""
        self.ui.pushButton.clicked.connect(self.load_early_image)
        self.ui.pushButton_2.clicked.connect(self.load_late_image)
        self.ui.pushButton_3.clicked.connect(self.analyze_images)

    def setup_window_resize_handler(self):
        """设置窗口大小变化处理器"""
        self.resize_timer = QtCore.QTimer(self)
        self.resize_timer.setSingleShot(True)
        self.resize_timer.timeout.connect(self.adjust_ui_layout)
        self.original_sizes = {}
        self.original_pixmaps = {}

    def store_original_sizes(self):
        """存储控件的原始尺寸和位置"""
        self.original_size = self.size()
        self.original_sizes = {
            'label_1': self.ui.label_1.geometry(),
            'label_2': self.ui.label_2.geometry(),
            'label': self.ui.label.geometry(),
            'label_3': self.ui.label_3.geometry(),
            'pushButton': self.ui.pushButton.geometry(),
            'pushButton_2': self.ui.pushButton_2.geometry(),
            'pushButton_3': self.ui.pushButton_3.geometry()
        }

    def eventFilter(self, source, event):
        """处理窗口大小变化事件"""
        if event.type() == QtCore.QEvent.Type.Resize:
            self.resize_timer.start(100)
        return super().eventFilter(source, event)

    def adjust_ui_layout(self):
        """根据窗口大小调整UI布局"""
        if not hasattr(self, 'original_size'):
            return

        width_ratio = self.width() / self.original_size.width()
        height_ratio = self.height() / self.original_size.height()

        for name, original_rect in self.original_sizes.items():
            widget = getattr(self.ui, name)
            new_x = int(original_rect.x() * width_ratio)
            new_y = int(original_rect.y() * height_ratio)
            new_width = int(original_rect.width() * width_ratio)
            new_height = int(original_rect.height() * height_ratio)
            widget.setGeometry(new_x, new_y, new_width, new_height)

            if name in ['label_1', 'label_2'] and name in self.original_pixmaps:
                pixmap = self.original_pixmaps[name]
                if pixmap and not pixmap.isNull():
                    scaled_pixmap = pixmap.scaled(
                        new_width, new_height,
                        QtCore.Qt.AspectRatioMode.KeepAspectRatio,
                        QtCore.Qt.TransformationMode.SmoothTransformation
                    )
                    widget.setPixmap(scaled_pixmap)

    def init_model(self):
        """初始化模型"""
        try:
            self.model = SharpGCE(base_dim=64).eval()
            state_dict = torch.load(
                './saved_models/best_G.pth',
                map_location='cpu',
                weights_only=True
            )
            self.model.load_state_dict(state_dict)
            self.early_path = None
            self.late_path = None
        except Exception as e:
            QtWidgets.QMessageBox.critical(
                self,
                "Model error",
                f"unable to load the model:\n{str(e)}"
            )

    def load_early_image(self):
        """加载早期图像"""
        path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self,
            "select early non-enhanced scan images",
            "",
            "medical images (*.png *.jpg *.dcm);;all files (*)"
        )
        if path:
            self.early_path = path
            self.display_image(path, self.ui.label_1, 'label_1')
            self.update_status()

    def load_late_image(self):
        """加载晚期图像"""
        path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self,
            "Select late enhancement images",
            "",
            "medical images (*.png *.jpg *.dcm);;all files (*)"
        )
        if path:
            self.late_path = path
            self.display_image(path, self.ui.label_2, 'label_2')
            self.update_status()

    def display_image(self, path, label, label_name):
        """显示图像(修改版，支持缩放)"""
        try:
            if path.lower().endswith('.dcm'):
                import pydicom
                ds = pydicom.dcmread(path)
                img = ds.pixel_array.astype(np.float32)
                img = (img - img.min()) / (img.max() - img.min()) * 255
                img = img.astype(np.uint8)
                qimage = QtGui.QImage(img.data, img.shape[1], img.shape[0],
                                      img.shape[1], QtGui.QImage.Format.Format_Grayscale8)
            else:
                qimage = QtGui.QImage(path)

            if qimage.isNull():
                raise ValueError("unable to read image files")

            self.original_pixmaps[label_name] = QtGui.QPixmap.fromImage(qimage)
            scaled_pixmap = self.original_pixmaps[label_name].scaled(
                label.width(), label.height(),
                QtCore.Qt.AspectRatioMode.KeepAspectRatio,
                QtCore.Qt.TransformationMode.SmoothTransformation
            )
            label.setPixmap(scaled_pixmap)

        except Exception as e:
            QtWidgets.QMessageBox.warning(
                self,
                "image errors",
                f"unable to load images:\n{str(e)}"
            )

    def update_status(self):
        """更新状态栏"""
        if self.early_path and self.late_path:
            self.statusBar().showMessage("Paired images have been loaded and are ready for analysis.", 5000)
        elif self.early_path:
            self.statusBar().showMessage("Early images have been loaded.Please load late images.", 3000)
        elif self.late_path:
            self.statusBar().showMessage("Late images have been loaded.Please load early images.", 3000)

    def analyze_images(self):
        """执行图像分析"""
        if not self.early_path or not self.late_path:
            QtWidgets.QMessageBox.warning(
                self,
                "data incomplete",
                "Please upload paired early and late images first!"
            )
            return

        if not self.model:
            QtWidgets.QMessageBox.critical(
                self,
                "System error",
                "AI model not loaded correctly!"
            )
            return

        progress = QtWidgets.QProgressDialog(
            "Analyzing images...",
            "Cancel", 0, 0, self
        )
        progress.setWindowModality(QtCore.Qt.WindowModality.WindowModal)
        progress.setCancelButton(None)
        progress.show()

        try:
            early = self.preprocess_image(self.early_path)
            late = self.preprocess_image(self.late_path)

            with torch.no_grad():
                counterfactual = self.model(early, late)

            self.result_window = ResultWindow(early, late, counterfactual)
            self.result_window.show()

        except Exception as e:
            QtWidgets.QMessageBox.critical(
                self,
                "Analysis error",
                f"Image analysis failed:\n{str(e)}"
            )
        finally:
            progress.close()

    def preprocess_image(self, path):
        """图像预处理"""
        try:
            if path.lower().endswith('.dcm'):
                import pydicom
                ds = pydicom.dcmread(path)
                img = ds.pixel_array.astype(np.float32)
                img = (img - img.min()) / (img.max() - img.min()) * 255
                img = img.astype(np.uint8)
            else:
                img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)

            if img is None:
                raise ValueError("Failure to read image file")

            img = cv2.resize(img, (256, 256), interpolation=cv2.INTER_LANCZOS4)
            tensor = torch.from_numpy(img).float().unsqueeze(0).unsqueeze(0) / 255.0
            return tensor

        except Exception as e:
            raise RuntimeError(f"Image preprocessing aborted: {str(e)}")


def main():
    """应用程序入口"""
    app = QtWidgets.QApplication(sys.argv)
    app.setStyle('Fusion')

    try:
        window = MedicalApp()
        window.show()
        sys.exit(app.exec())
    except Exception as e:
        QtWidgets.QMessageBox.critical(
            None,
            "Launch error",
            f"Application initialization failed:\n{str(e)}"
        )
        sys.exit(1)


if __name__ == "__main__":
    main()
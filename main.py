import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path

from PySide6.QtCore import QProcess, QThread, Qt
from PySide6.QtWidgets import (
    QApplication,
    QComboBox,
    QFileDialog,
    QFrame,
    QGridLayout,
    QGroupBox,
    QHeaderView,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QPlainTextEdit,
    QSpinBox,
    QSizePolicy,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
    QDialog,
)

from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure


@dataclass
class BenchmarkJob:
    # Один запуск C++-бенчмарка для выбранного контейнера и операции над множествами.
    container: str
    operation: str
    size: int
    threads: int
    overlap: int


@dataclass
class BenchmarkResultSet:
    # Набор результатов одного запуска: параметры + список режимов измерения.
    container: str
    operation: str
    size: int
    threads: int
    overlap: int
    results: list


OPERATION_LABELS = {
    "set_intersection": "Пересечение",
    "set_difference": "Разность A − B",
    "set_symmetric_difference": "Симметрическая разность",
}

MODE_LABELS = {
    "sequential": "Последовательно",
    "threads": "std::thread",
    "omp": "OpenMP",
}


class ChartWindow(QDialog):
    def __init__(self, result_sets, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Графики времени выполнения")
        self.resize(980, 650)
        self.setMinimumSize(760, 480)
        self.setWindowFlags(
            self.windowFlags() | Qt.WindowMinMaxButtonsHint | Qt.WindowSystemMenuHint
        )

        self.figure = Figure(figsize=(10, 7), tight_layout=True)
        self.canvas = FigureCanvas(self.figure)

        layout = QVBoxLayout(self)
        layout.addWidget(self.canvas)
        layout.setContentsMargins(10, 10, 10, 10)

        self.draw(result_sets)

    def draw(self, result_sets):
        self.figure.clear()

        if not result_sets:
            ax = self.figure.add_subplot(111)
            ax.set_title("Нет данных для графика")
            self.canvas.draw()
            return

        if len(result_sets) == 1:
            ax = self.figure.add_subplot(111)
            self._draw_single(ax, result_sets[0])
        else:
            cols = 2
            rows = (len(result_sets) + cols - 1) // cols
            axes = self.figure.subplots(rows, cols)

            if rows == 1:
                axes = list(axes)
            else:
                axes = axes.flatten()

            for i, result_set in enumerate(result_sets):
                self._draw_single(axes[i], result_set)

            for j in range(len(result_sets), rows * cols):
                axes[j].axis("off")

        self.canvas.draw()

    def _draw_single(self, ax, result_set: BenchmarkResultSet):
        modes = []
        times = []

        for item in result_set.results:
            mode = str(item.get("mode", ""))
            time_ms = float(item.get("time_ms", 0.0))
            modes.append(MODE_LABELS.get(mode, mode))
            times.append(time_ms)

        bars = ax.bar(modes, times)
        operation = OPERATION_LABELS.get(result_set.operation, result_set.operation)
        ax.set_title(f"{result_set.container} / {operation}")
        ax.set_xlabel("Режим")
        ax.set_ylabel("Время, мс")

        for bar, value in zip(bars, times):
            height = bar.get_height()
            ax.annotate(
                f"{value:.2f}",
                xy=(bar.get_x() + bar.get_width() / 2, height),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=9,
            )


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("STL множества: set_intersection / set_difference")
        self.resize(1320, 820)
        self.setMinimumSize(1120, 700)

        self.process = None
        self.last_stdout = ""
        self.current_job = None
        self.job_queue = []
        self.all_result_sets = []
        self.is_busy = False
        self.has_chart_data = False

        detected_threads = QThread.idealThreadCount() or os.cpu_count() or 4
        self.max_threads = max(4, detected_threads)

        central = QWidget()
        self.setCentralWidget(central)

        root = QVBoxLayout(central)
        root.setContentsMargins(18, 18, 18, 18)
        root.setSpacing(14)

        self.apply_light_theme()

        title = QLabel("Сравнение STL-операций над отсортированными множествами")
        title.setObjectName("pageTitle")
        subtitle = QLabel(
            "Программа создаёт два набора A и B, задаёт процент общих элементов и измеряет "
            "set_intersection, set_difference и set_symmetric_difference."
        )
        subtitle.setObjectName("pageSubtitle")
        subtitle.setWordWrap(True)
        root.addWidget(title)
        root.addWidget(subtitle)

        settings_group = QGroupBox("Параметры запуска")
        settings_group.setObjectName("card")
        settings_layout = QGridLayout(settings_group)
        settings_layout.setContentsMargins(14, 18, 14, 14)
        settings_layout.setHorizontalSpacing(14)
        settings_layout.setVerticalSpacing(12)
        root.addWidget(settings_group)

        self.container_box = QComboBox()
        self.container_box.addItem("vector — быстрый доступ по памяти", "vector")
        self.container_box.addItem("list — связный список", "list")

        self.operation_box = QComboBox()
        self.operation_box.addItem("set_intersection — общие элементы", "set_intersection")
        self.operation_box.addItem("set_difference — есть в A, но нет в B", "set_difference")
        self.operation_box.addItem(
            "set_symmetric_difference — есть только в одном наборе",
            "set_symmetric_difference",
        )

        self.size_box = QSpinBox()
        self.size_box.setRange(1, 100_000_000)
        self.size_box.setValue(1_000_000)
        self.size_box.setSingleStep(100_000)

        self.overlap_box = QSpinBox()
        self.overlap_box.setRange(0, 100)
        self.overlap_box.setValue(50)
        self.overlap_box.setSuffix(" %")

        self.threads_box = QSpinBox()
        self.threads_box.setRange(4, self.max_threads)
        self.threads_box.setValue(min(4, self.max_threads))

        self.exe_box = QLineEdit(str(self.default_exe_path()))
        self.exe_box.setPlaceholderText("Выберите скомпилированный C++ файл main.exe")

        self.browse_button = QPushButton("Обзор…")
        self.browse_button.setObjectName("secondaryButton")
        self.browse_button.clicked.connect(self.browse_exe)

        exe_row = QWidget()
        exe_layout = QHBoxLayout(exe_row)
        exe_layout.setContentsMargins(0, 0, 0, 0)
        exe_layout.setSpacing(8)
        exe_layout.addWidget(self.exe_box, 1)
        exe_layout.addWidget(self.browse_button)

        settings_layout.addWidget(self.create_labeled_field("Контейнер", self.container_box), 0, 0)
        settings_layout.addWidget(self.create_labeled_field("Операция", self.operation_box), 0, 1)
        settings_layout.addWidget(self.create_labeled_field("Размер каждого набора", self.size_box), 1, 0)
        settings_layout.addWidget(self.create_labeled_field("Общие элементы", self.overlap_box), 1, 1)
        settings_layout.addWidget(self.create_labeled_field("Потоки", self.threads_box), 2, 0)
        settings_layout.addWidget(self.create_labeled_field("C++ .exe", exe_row), 2, 1)

        button_row = QHBoxLayout()
        button_row.setSpacing(10)

        self.run_current_button = QPushButton("Запустить выбранную операцию")
        self.run_current_button.setObjectName("primaryButton")
        self.run_current_button.clicked.connect(self.run_current)

        self.run_all_button = QPushButton("Запустить все операции")
        self.run_all_button.clicked.connect(self.run_all_operations)

        self.show_chart_button = QPushButton("Показать график")
        self.show_chart_button.clicked.connect(self.show_chart)
        self.show_chart_button.setEnabled(False)

        button_row.addWidget(self.run_current_button)
        button_row.addWidget(self.run_all_button)
        button_row.addWidget(self.show_chart_button)
        button_row.addStretch()
        root.addLayout(button_row)

        divider = QFrame()
        divider.setFrameShape(QFrame.HLine)
        divider.setObjectName("divider")
        root.addWidget(divider)

        self.table = QTableWidget(0, 7)
        self.table.setObjectName("resultTable")
        self.table.setHorizontalHeaderLabels([
            "Контейнер",
            "Операция",
            "Режим",
            "Результат, элементов",
            "Время, мс",
            "Ускорение",
            "Комментарий",
        ])
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.table.verticalHeader().setVisible(False)
        self.table.setAlternatingRowColors(True)
        root.addWidget(self.table, 1)

        self.log_group = QGroupBox("Логи запуска")
        self.log_group.setObjectName("card")
        log_section = QVBoxLayout(self.log_group)
        log_section.setContentsMargins(12, 16, 12, 12)
        log_section.setSpacing(8)

        log_header_row = QHBoxLayout()
        log_header_row.addStretch()
        self.clear_log_button = QPushButton("Очистить лог")
        self.clear_log_button.setObjectName("secondaryButton")
        self.clear_log_button.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Fixed)
        log_header_row.addWidget(self.clear_log_button)
        log_section.addLayout(log_header_row)

        self.log = QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setMaximumHeight(155)
        self.log.setPlaceholderText("Здесь появятся команда запуска, JSON-ответ и сообщения об ошибках.")
        self.clear_log_button.clicked.connect(self.log.clear)
        log_section.addWidget(self.log)
        root.addWidget(self.log_group)

        self.chart_window = None

    def apply_light_theme(self):
        self.setStyleSheet(
            """
            QMainWindow, QWidget {
                background: #f6f8fb;
                color: #1f2937;
                font-size: 13px;
            }
            QLabel#pageTitle {
                font-size: 22px;
                font-weight: 700;
                color: #111827;
            }
            QLabel#pageSubtitle {
                font-size: 13px;
                color: #4b5563;
            }
            QGroupBox#card {
                background: #ffffff;
                border: 1px solid #d9e1ec;
                border-radius: 12px;
                margin-top: 10px;
                font-weight: 600;
            }
            QGroupBox#card::title {
                subcontrol-origin: margin;
                left: 12px;
                padding: 0 6px;
                color: #111827;
            }
            QLabel#fieldLabel {
                color: #374151;
                font-weight: 600;
            }
            QLineEdit, QComboBox, QSpinBox, QPlainTextEdit {
                background: #ffffff;
                border: 1px solid #cfd8e3;
                border-radius: 8px;
                padding: 7px 9px;
                selection-background-color: #2563eb;
                selection-color: #ffffff;
            }
            QComboBox::drop-down {
                border: none;
                width: 24px;
            }
            QPushButton {
                background: #ffffff;
                color: #1f2937;
                border: 1px solid #cbd5e1;
                border-radius: 9px;
                padding: 9px 14px;
                font-weight: 600;
            }
            QPushButton:hover {
                background: #edf4ff;
                border-color: #93c5fd;
            }
            QPushButton:disabled {
                color: #9ca3af;
                background: #f3f4f6;
                border-color: #e5e7eb;
            }
            QPushButton#primaryButton {
                background: #2563eb;
                color: #ffffff;
                border-color: #2563eb;
            }
            QPushButton#primaryButton:hover {
                background: #1d4ed8;
                border-color: #1d4ed8;
            }
            QPushButton#secondaryButton {
                padding: 7px 12px;
            }
            QTableWidget#resultTable {
                background: #ffffff;
                alternate-background-color: #f8fafc;
                gridline-color: #e5e7eb;
                border: 1px solid #d9e1ec;
                border-radius: 10px;
            }
            QHeaderView::section {
                background: #eef2f7;
                color: #111827;
                border: none;
                border-right: 1px solid #d9e1ec;
                padding: 8px;
                font-weight: 700;
            }
            QFrame#divider {
                color: #d9e1ec;
            }
            """
        )

    def default_exe_path(self) -> Path:
        script_path = Path(sys.argv[0]).resolve() if sys.argv and sys.argv[0] else Path.cwd()
        if script_path.is_file():
            return script_path.with_name("main.exe")
        return Path.cwd() / "main.exe"

    def create_labeled_field(self, label_text: str, control: QWidget) -> QWidget:
        wrapper = QWidget()
        layout = QVBoxLayout(wrapper)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(5)

        label = QLabel(label_text)
        label.setObjectName("fieldLabel")
        layout.addWidget(label)
        layout.addWidget(control)
        return wrapper

    def browse_exe(self):
        start_dir = self.exe_box.text().strip()
        if start_dir and Path(start_dir).exists():
            directory = str(Path(start_dir).parent if Path(start_dir).is_file() else Path(start_dir))
        else:
            directory = str(Path.cwd())

        filename, _ = QFileDialog.getOpenFileName(
            self,
            "Выберите C++ исполняемый файл",
            directory,
            "Executable files (*.exe);;All files (*)",
        )
        if filename:
            self.exe_box.setText(filename)

    def append_log(self, text: str):
        if text:
            self.log.appendPlainText(text)

    def update_chart_button_state(self):
        self.show_chart_button.setEnabled(self.has_chart_data and not self.is_busy)

    def set_busy(self, busy: bool):
        self.is_busy = busy
        self.run_current_button.setEnabled(not busy)
        self.run_all_button.setEnabled(not busy)
        self.container_box.setEnabled(not busy)
        self.operation_box.setEnabled(not busy)
        self.size_box.setEnabled(not busy)
        self.overlap_box.setEnabled(not busy)
        self.threads_box.setEnabled(not busy)
        self.exe_box.setEnabled(not busy)
        self.browse_button.setEnabled(not busy)
        self.update_chart_button_state()

    def get_exe_path(self) -> str:
        return self.exe_box.text().strip()

    def get_common_job(self, operation: str = None) -> BenchmarkJob:
        if operation is None:
            operation = self.operation_box.currentData()

        return BenchmarkJob(
            container=self.container_box.currentData(),
            operation=operation,
            size=self.size_box.value(),
            threads=self.threads_box.value(),
            overlap=self.overlap_box.value(),
        )

    def reset_results(self):
        self.table.setRowCount(0)
        self.all_result_sets = []
        self.has_chart_data = False
        self.update_chart_button_state()

    def run_current(self):
        self.reset_results()
        self.job_queue = [self.get_common_job()]
        self.start_next_job()

    def run_all_operations(self):
        self.reset_results()
        operations = [
            "set_intersection",
            "set_difference",
            "set_symmetric_difference",
        ]
        self.job_queue = [self.get_common_job(operation=op) for op in operations]
        self.start_next_job()

    def start_next_job(self):
        exe_path = self.get_exe_path()
        if not exe_path:
            QMessageBox.warning(self, "Ошибка", "Сначала выберите C++ файл .exe через кнопку «Обзор…».")
            return

        exe_file = Path(exe_path)
        if not exe_file.exists():
            QMessageBox.critical(self, "Файл не найден", f"Не найден исполняемый файл:\n{exe_path}")
            return

        if not self.job_queue:
            self.set_busy(False)
            return

        self.current_job = self.job_queue.pop(0)
        job = self.current_job

        args = [
            "--container", job.container,
            "--operation", job.operation,
            "--size", str(job.size),
            "--threads", str(job.threads),
            "--overlap", str(job.overlap),
        ]

        readable_operation = OPERATION_LABELS.get(job.operation, job.operation)
        self.append_log(
            f"Запуск: {Path(exe_path).name} | контейнер={job.container}, "
            f"операция={readable_operation}, размер={job.size}, пересечение={job.overlap}%, потоки={job.threads}"
        )

        self.set_busy(True)
        self.last_stdout = ""

        self.process = QProcess(self)
        self.process.setProgram(exe_path)
        self.process.setArguments(args)
        self.process.readyReadStandardOutput.connect(self.read_stdout)
        self.process.readyReadStandardError.connect(self.read_stderr)
        self.process.finished.connect(self.process_finished)
        self.process.start()

        if not self.process.waitForStarted(3000):
            self.set_busy(False)
            QMessageBox.critical(self, "Ошибка запуска", "Не удалось запустить выбранный .exe файл.")
            self.append_log("Ошибка запуска процесса.")
            self.job_queue = []
            self.current_job = None

    def read_stdout(self):
        data = bytes(self.process.readAllStandardOutput()).decode("utf-8", errors="replace")
        if data.strip():
            self.append_log(data.strip())
        self.last_stdout += data

    def read_stderr(self):
        data = bytes(self.process.readAllStandardError()).decode("utf-8", errors="replace")
        if data.strip():
            self.append_log("[stderr] " + data.strip())

    def process_finished(self, exit_code, exit_status):
        if exit_code != 0:
            self.append_log(f"Процесс завершился с кодом {exit_code}.")

        raw = self.last_stdout.strip()
        self.last_stdout = ""

        if not raw:
            self.set_busy(False)
            QMessageBox.warning(self, "Ошибка", "C++ программа не вернула JSON-результат.")
            self.job_queue = []
            self.current_job = None
            return

        try:
            payload = json.loads(raw.splitlines()[-1])
        except Exception as e:
            self.set_busy(False)
            QMessageBox.critical(self, "Ошибка JSON", f"Не удалось разобрать результат:\n{e}\n\nДанные:\n{raw}")
            self.job_queue = []
            self.current_job = None
            return

        result_set = BenchmarkResultSet(
            container=str(payload.get("container", self.current_job.container)),
            operation=str(payload.get("operation", self.current_job.operation)),
            size=int(payload.get("size", self.current_job.size)),
            threads=int(payload.get("threads", self.current_job.threads)),
            overlap=int(payload.get("overlap_percent", self.current_job.overlap)),
            results=payload.get("results", []),
        )

        self.all_result_sets.append(result_set)
        self.has_chart_data = True
        self.fill_table_one_result_set(result_set)

        self.append_log(
            f"Готово ✅  {result_set.container} / "
            f"{OPERATION_LABELS.get(result_set.operation, result_set.operation)}"
        )

        self.current_job = None

        if self.job_queue:
            self.start_next_job()
        else:
            self.set_busy(False)

    def fill_table_one_result_set(self, result_set: BenchmarkResultSet):
        results = result_set.results

        seq_time = None
        for item in results:
            if str(item.get("mode", "")) == "sequential":
                seq_time = float(item.get("time_ms", 0.0))
                break

        start_row = self.table.rowCount()
        self.table.setRowCount(start_row + len(results))

        operation_text = OPERATION_LABELS.get(result_set.operation, result_set.operation)

        for i, item in enumerate(results):
            row = start_row + i
            mode = str(item.get("mode", ""))
            result_count = int(item.get("result_count", 0))
            time_ms = float(item.get("time_ms", 0.0))
            checksum = int(item.get("checksum", 0))

            if seq_time and seq_time > 0 and time_ms > 0:
                pct = ((seq_time / time_ms) - 1.0) * 100.0
                speedup_text = f"{pct:+.2f}%"
            else:
                speedup_text = "0.00%"

            note = {
                "sequential": "Базовый STL-вызов",
                "threads": "Разбиение по диапазонам значений",
                "omp": "OpenMP или запасной режим",
            }.get(mode, "")
            if checksum:
                note = f"{note}; checksum={checksum}"

            self.table.setItem(row, 0, QTableWidgetItem(result_set.container))
            self.table.setItem(row, 1, QTableWidgetItem(operation_text))
            self.table.setItem(row, 2, QTableWidgetItem(MODE_LABELS.get(mode, mode)))
            self.table.setItem(row, 3, QTableWidgetItem(str(result_count)))
            self.table.setItem(row, 4, QTableWidgetItem(f"{time_ms:.3f}"))
            self.table.setItem(row, 5, QTableWidgetItem(speedup_text))
            self.table.setItem(row, 6, QTableWidgetItem(note))

    def show_chart(self):
        if not self.all_result_sets:
            QMessageBox.information(self, "График", "Сначала запустите хотя бы одну операцию.")
            return

        if self.chart_window is not None:
            self.chart_window.close()

        self.chart_window = ChartWindow(self.all_result_sets, self)
        self.chart_window.show()
        self.chart_window.raise_()
        self.chart_window.activateWindow()


def main():
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    win = MainWindow()
    win.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()

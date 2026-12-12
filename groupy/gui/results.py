"""Lazy Qt table over the original records. Imported only after PySide6 is available."""

from PySide6 import QtCore


class ResultsModel(QtCore.QAbstractTableModel):
    def __init__(self, records, parent=None):
        super().__init__(parent)
        self.records = records
        keys = dict.fromkeys(key for record in records for key in record)
        self.columns = [key for key in ("sample_id", "smiles", "error", "note") if key in keys]
        self.columns.extend(key for key in keys if key not in {"sample_id", "smiles", "error", "note"})
        self.order = list(range(len(records)))

    def rowCount(self, parent=QtCore.QModelIndex()):
        return 0 if parent.isValid() else len(self.order)

    def columnCount(self, parent=QtCore.QModelIndex()):
        return 0 if parent.isValid() else len(self.columns)

    def headerData(self, section, orientation, role=QtCore.Qt.DisplayRole):
        if role == QtCore.Qt.DisplayRole:
            if orientation == QtCore.Qt.Horizontal:
                return self.columns[section]
            return self.order[section] + 1

    def data(self, index, role=QtCore.Qt.DisplayRole):
        if not index.isValid():
            return None
        row = self.order[index.row()]
        if role == QtCore.Qt.UserRole:
            return row
        if role in (QtCore.Qt.DisplayRole, QtCore.Qt.ToolTipRole):
            value = self.records[row].get(self.columns[index.column()])
            return value if role == QtCore.Qt.DisplayRole or value is None else str(value)

    def sort(self, column, order=QtCore.Qt.AscendingOrder):
        if not 0 <= column < len(self.columns):
            return
        key = self.columns[column]

        def sort_key(row):
            value = self.records[row].get(key)
            if isinstance(value, (int, float)):
                return 0, value
            return 1, "" if value is None else str(value)

        self.layoutAboutToBeChanged.emit()
        previous = self.persistentIndexList()
        selected = [(self.order[idx.row()], idx.column()) for idx in previous]
        self.order.sort(key=sort_key, reverse=order == QtCore.Qt.DescendingOrder)
        if selected:
            positions = {row: i for i, row in enumerate(self.order)}
            self.changePersistentIndexList(previous, [self.index(positions[row], col) for row, col in selected])
        self.layoutChanged.emit()

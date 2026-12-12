"""Lazy Qt table over the original records. Imported only after PySide6 is available."""

from PySide6 import QtCore


STATUS_LABELS = {
    "error": "Failed",
    "unavailable": "Unavailable",
    "review": "Review",
    "partial": "Partial",
    "no_flags": "No flags",
}


def review_text(record):
    """Group repeated explanations, especially for skipped derived properties."""
    lines = [text for text in (record.get("error"), record.get("domain_warning")) if text]
    if record.get("prediction_status") == "no_flags":
        lines.append("No flags from the MG checks. Prediction accuracy is not guaranteed.")
    by_reason = {}
    for key, reason in record.get("property_notes", {}).items():
        by_reason.setdefault(reason, []).append(key)
    for reason, keys in by_reason.items():
        lines.append(f"{', '.join(keys)}: {reason}")
    return "\n\n".join(lines)


class ResultsModel(QtCore.QAbstractTableModel):
    def __init__(self, records, parent=None):
        super().__init__(parent)
        self.records = records
        keys = dict.fromkeys(key for record in records for key in record)
        if "prediction_status" in keys:
            first = ("sample_id", "smiles", "prediction_status")
            last = ("error", "domain_warning", "note")
        else:
            first = ("sample_id", "smiles", "error", "note")
            last = ()
        hidden = {*first, *last, "property_notes"}
        self.columns = [key for key in first if key in keys]
        self.columns.extend(key for key in keys if key not in hidden)
        self.columns.extend(key for key in last if key in keys)
        self.order = list(range(len(records)))

    def rowCount(self, parent=QtCore.QModelIndex()):
        return 0 if parent.isValid() else len(self.order)

    def columnCount(self, parent=QtCore.QModelIndex()):
        return 0 if parent.isValid() else len(self.columns)

    def headerData(self, section, orientation, role=QtCore.Qt.DisplayRole):
        if role == QtCore.Qt.DisplayRole:
            if orientation == QtCore.Qt.Horizontal:
                key = self.columns[section]
                return {"prediction_status": "MG status", "sample_id": "Sample"}.get(key, key)
            return self.order[section] + 1

    def data(self, index, role=QtCore.Qt.DisplayRole):
        if not index.isValid():
            return None
        row = self.order[index.row()]
        if role == QtCore.Qt.UserRole:
            return row
        if role in (QtCore.Qt.DisplayRole, QtCore.Qt.ToolTipRole):
            record = self.records[row]
            key = self.columns[index.column()]
            value = record.get(key)
            if key == "prediction_status":
                if role == QtCore.Qt.ToolTipRole:
                    return review_text(record)
                return STATUS_LABELS[value]
            if role == QtCore.Qt.ToolTipRole:
                reason = record.get("property_notes", {}).get(key)
                if reason:
                    return reason if value is None else f"{value}\n{reason}"
                if value == "?" and "error" in record:
                    return record["error"]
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

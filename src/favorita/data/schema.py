TRAIN_DTYPES = {
    "id": "int32", "store_nbr": "int16", "item_nbr": "int32",
    "unit_sales": "float32", "onpromotion": "object",  # có giá trị thiếu nên đọc dạng object
}

# bảng nhỏ: tên file -> (dtype, cột ngày cần parse)
SMALL_TABLES = {
    "test": (
        {"id": "int32", "store_nbr": "int16", "item_nbr": "int32", "onpromotion": "object"},
        ["date"],
    ),
    "stores": (
        {"store_nbr": "int16", "city": "category", "state": "category",
         "type": "category", "cluster": "int8"},
        [],
    ),
    "items": (
        {"item_nbr": "int32", "family": "category", "class": "int16", "perishable": "int8"},
        [],
    ),
    "transactions": ({"store_nbr": "int16", "transactions": "int32"}, ["date"]),
    "oil": ({"dcoilwtico": "float32"}, ["date"]),
    "holidays_events": (
        {"type": "category", "locale": "category", "locale_name": "category",
         "description": "string"},
        ["date"],
    ),
}
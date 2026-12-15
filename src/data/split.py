# Chia Train / Dev / Test, giữ tỉ lệ các nhóm danh mục
from sklearn.model_selection import train_test_split

from src import config


def split_data(df):
    result = df[["listing_id", "category_group"]].copy()
    result["split"] = "train"
    if result["category_group"].value_counts().min() < 10:
        raise ValueError("Có nhóm còn dưới 10 sản phẩm sau lọc. Xem reports/eda_report.xlsx và cào thêm.")
    temp_size = config.DEV_SIZE + config.TEST_SIZE
    _, temp = train_test_split(result, test_size=temp_size, random_state=config.SEED,
                               stratify=result["category_group"])
    dev, test = train_test_split(temp, test_size=config.TEST_SIZE / temp_size,
                                 random_state=config.SEED, stratify=temp["category_group"])
    result.loc[dev.index, "split"] = "dev"
    result.loc[test.index, "split"] = "test"
    return result


def summarize_splits(splits):
    """Bảng số bài theo (category_group x split) để kiểm tra phân tầng."""
    table = splits.groupby(["category_group", "split"]).size().unstack(fill_value=0)
    return table.reindex(columns=["train", "dev", "test"], fill_value=0)


def check_split_ratio(splits, tolerance=0.02):
    """Kiểm tra tỉ lệ train/dev/test đúng cấu hình (sai số tolerance). Ném ValueError nếu lệch."""
    ratios = splits["split"].value_counts(normalize=True)
    expected = {"train": config.TRAIN_SIZE, "dev": config.DEV_SIZE, "test": config.TEST_SIZE}
    for name, target in expected.items():
        actual = float(ratios.get(name, 0.0))
        if abs(actual - target) > tolerance:
            raise ValueError(f"Tỉ lệ {name} = {actual:.3f}, lệch quá {tolerance} so với {target}")
    return {name: round(float(ratios.get(name, 0.0)), 4) for name in expected}

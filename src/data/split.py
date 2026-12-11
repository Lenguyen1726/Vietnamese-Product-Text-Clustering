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

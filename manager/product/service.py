import json
from datetime import datetime
from pathlib import Path


class ProductService:
    """商品信息服务类"""

    def __init__(self):
        self._categories = {}
        self._products = {}
        self._all_products = {}
        self._last_update_time = datetime.now()

        # 初始化时加载商品数据
        self._load_product_data()

    def _load_product_data(self):
        """加载商品数据"""
        products_str = Path("resources/products.json").read_text()
        categories = json.loads(products_str)
        for category in categories:
            cat_id = category["id"]
            cat_name = category["name"]
            cat_desc = category.get("description", "")
            products = category["products"]
            products_dict = {}
            for product in products:
                product_id = product["id"]
                products_dict[product_id] = product
                self._all_products[product_id] = product
            self._categories[cat_id] = {
                "id": cat_id,
                "name": cat_name,
                "description": cat_desc,
                "product_count": len(products)
            }
            self._products[cat_id] = products_dict
        self._last_update_time = datetime.now()

    def get_categories(self):
        """获取所有商品类目"""
        return list(self._categories.values())

    def get_category(self, category_id):
        """获取指定类目的信息"""
        return self._categories.get(category_id)

    def get_products_by_category(self, category_id):
        """获取指定类目下的所有商品"""
        return list(self._products.get(category_id, {}).values())

    def get_product_by_id(self, product_id):
        """获取指定商品的信息"""
        return self._all_products.get(product_id)

    def get_update_time(self):
        """获取商品数据的最后更新时间"""
        return self._last_update_time.isoformat()
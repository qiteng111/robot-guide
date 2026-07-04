from collections import OrderedDict

class FIFODict(OrderedDict):
    """
    先进先出的字典实现
    - 当key被更新时，该key会被移动到字典的末尾
    - 当字典达到最大容量时，会删除最旧的元素（最前面的元素）
    """
    
    def __init__(self, maxsize=None, *args, **kwargs):
        """
        初始化FIFO字典
        
        Args:
            maxsize: 最大容量，如果为None则不限制大小
            *args, **kwargs: 传递给父类的参数
        """
        self.maxsize = maxsize
        super().__init__(*args, **kwargs)
        self._check_size_limit()
    
    def __setitem__(self, key, value):
        """
        设置键值对，如果key已存在则更新其位置
        """
        # 如果key已存在，先删除它（这样后续添加时会放到末尾）
        if key in self:
            del self[key]
        # 调用父类方法添加键值对
        super().__setitem__(key, value)
        # 检查大小限制
        self._check_size_limit()
    
    def update(self, *args, **kwargs):
        """
        更新字典，保持FIFO特性
        """
        if args:
            if len(args) > 1:
                raise TypeError("update expected at most 1 argument, got %d" % len(args))
            other = args[0]
            if hasattr(other, 'keys'):
                for key in other.keys():
                    self[key] = other[key]
            else:
                for key, value in other:
                    self[key] = value
        
        for key, value in kwargs.items():
            self[key] = value
    
    def _check_size_limit(self):
        """
        检查并维护大小限制
        """
        if self.maxsize is not None:
            # 如果超过最大容量，删除最旧的元素
            while len(self) > self.maxsize:
                self.popitem(last=False)
    
    def get_oldest_key(self):
        """
        获取最旧的key（最先加入的key）
        
        Returns:
            最旧的key，如果字典为空则返回None
        """
        if not self:
            return None
        return next(iter(self))
    
    def get_newest_key(self):
        """
        获取最新的key（最后加入的key）
        
        Returns:
            最新的key，如果字典为空则返回None
        """
        if not self:
            return None
        return next(reversed(self))


# 测试代码
if __name__ == "__main__":
    # 测试1: 基本功能测试
    print("=== 测试1: 基本功能 ===")
    fifo_dict = FIFODict(maxsize=2)
    
    # 添加元素
    fifo_dict['a'] = 1
    fifo_dict['b'] = 2
    fifo_dict['c'] = 3
    
    print("初始字典:", dict(fifo_dict))
    print("最旧key:", fifo_dict.get_oldest_key())
    print("最新key:", fifo_dict.get_newest_key())
    
    # 更新已存在的key
    fifo_dict['b'] = 20
    print("更新b后的字典:", dict(fifo_dict))
    print("最旧key:", fifo_dict.get_oldest_key())
    print("最新key:", fifo_dict.get_newest_key())
    
    # 测试2: 容量限制测试
    print("\n=== 测试2: 容量限制 ===")
    fifo_dict_limited = FIFODict(maxsize=3)
    
    fifo_dict_limited['a'] = 1
    fifo_dict_limited['b'] = 2
    fifo_dict_limited['c'] = 3
    print("添加3个元素后:", dict(fifo_dict_limited))
    
    fifo_dict_limited['d'] = 4  # 应该会删除最旧的'a'
    print("添加第4个元素后:", dict(fifo_dict_limited))
    
    # 测试3: 更新操作测试
    print("\n=== 测试3: 更新操作 ===")
    fifo_dict = FIFODict(maxsize=3)
    fifo_dict['a'] = 1
    fifo_dict['b'] = 2
    fifo_dict['c'] = 3
    
    print("初始状态:", dict(fifo_dict))
    
    # 更新中间的key
    fifo_dict['b'] = 200
    print("更新b后:", dict(fifo_dict))
    
    # 添加新key，应该删除最旧的'a'
    fifo_dict['d'] = 4
    print("添加d后:", dict(fifo_dict))
    
    # 测试4: 批量更新
    print("\n=== 测试4: 批量更新 ===")
    fifo_dict = FIFODict(maxsize=4)
    fifo_dict.update({'a': 1, 'b': 2, 'c': 3})
    print("批量更新后:", dict(fifo_dict))
    
    fifo_dict.update({'b': 20, 'd': 4})
    print("再次更新后:", dict(fifo_dict))
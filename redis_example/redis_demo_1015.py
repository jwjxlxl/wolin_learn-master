# 安装redis所需要的依赖  pip install redis
import time

import redis

from utils import get_model

# 建立一个到redis的连接
conn = redis.Redis(host="192.168.142.128", port=6379, password="123456")

class Product:
    def __init__(self, id, name, price):
        self.id = id
        self.name = name
        self.price = price

# 写一个方法，实现对模型的简单的问答
def ask(query: str):
    prefix = "query_"
    key = prefix + query
    # 先从缓存数据库中查询问题：
    if conn.get(key):
        return conn.get(key)

    '''
       假如获取的数据是从数据库查询，如果查询的数据量很大，并且很频繁
       可以把经常查询的数据放到redis中，加快数据查询的速度，降低数据库的压力
    '''

    # 实例化一个模型
    model = get_model("qwen")

    response = model.invoke(query)

    # 写入缓存
    conn.set(key, response.content, 300)

    return response.content

if __name__ == '__main__':
    # print(conn.ping()
    """
    # 获取数据 byte
    print(conn.get("name").decode("utf-8"))
    print(conn.get("age"))

    # 向redis中国写入数据
    # conn.set("age", 20, 10)
    print(conn.get("age"))

    # 更新数据
    conn.set("name", "yuxuan")
    print(conn.get("name").decode("utf-8"))
    """

    # 序列化和反序列化
    '''
        序列化： 把语言中的对象转换为字节流
        反序列化：把字节流转换为语言中的对象
        
    JSON：
        序列化：json.dumps()
        反序列化：json.loads()
        
    '''
    import pickle
    # s1 = {"name": "yuxuan", "age": 20}
    # 序列化
    # s1_bytes = pickle.dumps(s1)
    # print(s1_bytes)
    # # 反序列化
    # s1_dict = pickle.loads(s1_bytes)
    # print(s1_dict)

    # 向Redis中存储对象
    # p1 = Product(1, "iphone", 10000)
    # # 把p1序列化
    # # conn.set("p1", pickle.dumps(p1))
    #
    # # 从Redis中读取对象
    # iphone01 = pickle.loads(conn.get("p1"))
    # print(iphone01.name)
    # print(iphone01.price)

    '''
        在一个项目中，需要使用到Redis作为缓存的数据库
        把对Redis中建立连接和对Redis的操作封装成一个类
    '''

    start_time = time.time()
    res = ask("python 起源于哪一年？")
    print(res.decode("utf-8"))
    print("耗时：", time.time() - start_time)
# python 中的反射机制
# 在运行时 runtime

class Student:
    def __init__(self, name, age):
        self.name = name
        self.age = age


    def study(self):
        print(f"{self.name} is studying...")


def add(a, b):
    sum = a + b
    return sum


if __name__ == '__main__':
    ou = Student("马飞健", 22)
    print(ou.name)



    if hasattr(ou, "height"):
        print(ou.height)

    ou.study()
    if hasattr(ou, "play_game"):
        ou.play_game()

    # 在运行时获取对象的属性
    print("name属性", getattr(ou, "name"))

    # 在运行时动态设置对象的属性
    if hasattr(ou, "score") == False:
        setattr(ou, "score", 99)

    print("score属性", getattr(ou, "score"))
    print(ou.score)


    # add_stu(ou)

    # ou的对象的生命周期，引用计数器， Python中的垃圾回收机制

add(10, 20)

print("add函数")
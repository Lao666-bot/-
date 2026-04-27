import sys, re
sys.stdout.reconfigure(encoding='utf-8')

CHITCHAT_KEYWORDS = [
    r'(?:去|到|飞|高铁|动车|自驾|坐飞机|坐火车).{0,6}(?:玩|旅游|旅行|出差)',
    r'(?:旅游|旅行|出游|度假|出差|景点|景区|门票|攻略)',
    r'(?:帮我?|请|能不能|可以).{0,4}(?:做|写|编|翻译|总结|解释|推荐|查|搜|找)',
    r'(?:什么意思|什么是|怎么写|怎么做|怎么算|怎么弄|如何)',
    r'(?:成语|古诗|名人|历史|地理|科学|数学|英语|公式)',
    r'(?:明天|后天|下周|这周|周末).{0,6}(?:天气|温度|几度|下雨|晴天)',
    r'(?:天气预报|穿什么|带伞|要不要带)',
    r'(?:新闻|热点|最近怎么样|消息)',
    r'(?:感冒|发烧|头痛|肚子疼|不舒服|生病|医院|吃药)',
    r'(?:减肥|健身|运动|跑步|游泳|瑜伽)',
    r'(?:菜谱|食谱|做饭|怎么做菜)',
]

HOME_OVERRIDE_KEYWORDS = [
    r'(?:开|关|打开|关闭|调|设置).{0,6}(?:灯|空调|窗帘|电视|音响|风扇|加湿器|净化器|机器人)',
    r'(?:温度|湿度|空调|灯光|窗帘|电视|音响).{0,6}(?:开|关|调|设置)',
    r'(?:几点|什么时候).{0,6}(?:开|关|提醒|叫我|叫醒)',
]

def l1_5_chitchat_filter(text):
    for p in HOME_OVERRIDE_KEYWORDS:
        if re.search(p, text):
            return False
    for p in CHITCHAT_KEYWORDS:
        if re.search(p, text):
            return True
    return False

test_cases = [
    ("我明天想去黄山玩，帮我做个计划", True, "L3"),
    ("黄山有什么好玩的", True, "L3"),
    ("明天天气怎么样", True, "L3"),
    ("帮我写一首诗", True, "L3"),
    ("感冒了怎么办", True, "L3"),
    ("怎么做番茄炒蛋", True, "L3"),
    ("什么是量子力学", True, "L3"),
    ("帮我开空调", False, "L2"),
    ("把灯关掉", False, "L2"),
    ("调高一点温度", False, "L2"),
    ("空调设置为26度", False, "L2"),
    ("你好", False, "L2"),
    ("帮我查一下黄山天气", True, "L3"),
    ("黄山天气怎么样，帮我把空调打开", False, "L2"),
    # additional edge cases
    ("今天心情不好", False, "L2"),       # ambiguous, L2 handles
    ("谢谢你", False, "L2"),             # simple thanks, L2 handles
    ("讲个笑话", True, "L3"),            # general request
    ("外面下雨了", False, "L2"),         # could be condition trigger
    ("几点了", False, "L2"),             # simple question
]

print("L1.5 Chitchat Filter Test")
print("=" * 70)
all_pass = True
for text, expected, label in test_cases:
    result = l1_5_chitchat_filter(text)
    status = "PASS" if result == expected else "FAIL"
    if status == "FAIL":
        all_pass = False
    dest = "L3" if result else "L2"
    print(f"  [{status}] {text:<35} -> {dest:3} (expect {label})")
print("=" * 70)
print(f"All passed: {all_pass}")

"""生成/更新混合训练数据集：simple/chain/timer/condition/delay/cancel + 日常对话
===============================================================================
基于 interactive.py 的 LAYER2_SYSTEM_PROMPT（带 command_type 的六类输出格式）
训练数据格式：messages 三元组 (system / user / assistant)

工作流程：
  1. 读取已有的 mixed_train_data.json（如存在）
  2. 更新所有 System Prompt 为最新版（从 interactive.py 导入）
  3. 追加 COMPLEX_TRAINING_DATA 和 CONVERSATION_DATA 中的新条目（按 user 内容去重）
  4. 保存回 mixed_train_data.json
"""
import json
import os
import sys

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# 确保能导入同目录的 interactive 模块（获取 LAYER2_SYSTEM_PROMPT）
sys.path.insert(0, BASE_DIR)
from interactive import LAYER2_SYSTEM_PROMPT

MIXED_SYSTEM_PROMPT = LAYER2_SYSTEM_PROMPT


# ═══════════════════════════════════════════════════════════
#  一、原有 simple 数据升级：旧格式 {"event": ...} → 新格式 {"command_type": "simple", "event": ...}
# ═══════════════════════════════════════════════════════════

def upgrade_simple_response(old_response: str) -> str:
    """将旧的 {"event": "xxx"} 格式升级为 {"command_type": "simple", "event": "xxx"}"""
    try:
        data = json.loads(old_response)
        if "event" in data and data.get("event") is not None and data.get("event") != "null":
            data["command_type"] = "simple"
            return json.dumps(data, ensure_ascii=False)
    except (json.JSONDecodeError, TypeError):
        pass
    return old_response  # 非JSON（如自然语言对话），保持原样


# ═══════════════════════════════════════════════════════════
#  二、新增复杂场景训练数据（5 类 command_type）
# ═══════════════════════════════════════════════════════════

COMPLEX_TRAINING_DATA = [
    # ──────────────────────────────────────────────
    #  1. chain — 连锁动作（多设备同时操作）
    # ──────────────────────────────────────────────
    # 基础双设备
    ("打开灯光并且关上窗帘", "{\"command_type\": \"chain\", \"actions\": [{\"event\": \"light_on\"}, {\"event\": \"curtain_off\"}]}"),
    ("开灯同时打开空调", "{\"command_type\": \"chain\", \"actions\": [{\"event\": \"light_on\"}, {\"event\": \"ac_on_cool\"}]}"),
    ("打开电视并且播放音乐", "{\"command_type\": \"chain\", \"actions\": [{\"event\": \"tv_on\"}, {\"event\": \"speaker_play\"}]}"),
    ("关灯并且关空调", "{\"command_type\": \"chain\", \"actions\": [{\"event\": \"light_off\"}, {\"event\": \"ac_off\"}]}"),
    ("打开风扇同时开净化器", "{\"command_type\": \"chain\", \"actions\": [{\"event\": \"fan_on\"}, {\"event\": \"purifier_on\"}]}"),
    ("打开加湿器并且开风扇", "{\"command_type\": \"chain\", \"actions\": [{\"event\": \"humidifier_on\"}, {\"event\": \"fan_on\"}]}"),
    ("开灯然后把窗帘打开", "{\"command_type\": \"chain\", \"actions\": [{\"event\": \"light_on\"}, {\"event\": \"curtain_on\"}]}"),
    ("打开空调关上窗帘", "{\"command_type\": \"chain\", \"actions\": [{\"event\": \"ac_on_cool\"}, {\"event\": \"curtain_off\"}]}"),
    ("开灯再打开电视", "{\"command_type\": \"chain\", \"actions\": [{\"event\": \"light_on\"}, {\"event\": \"tv_on\"}]}"),
    # 带参数的 chain
    ("开空调制冷26度然后打开风扇", "{\"command_type\": \"chain\", \"actions\": [{\"event\": \"ac_on_cool\", \"params\": {\"temp\": \"26\"}}, {\"event\": \"fan_on\"}]}"),
    ("把灯调到50%亮度并且打开空调", json.dumps({"command_type": "chain", "actions": [{"event": "light_set_brightness", "params": {"brightness": "50"}}, {"event": "ac_on_cool"}]}, ensure_ascii=False)),
    ("开空调制热然后关掉窗帘", "{\"command_type\": \"chain\", \"actions\": [{\"event\": \"ac_on_heat\"}, {\"event\": \"curtain_off\"}]}"),
    # 三设备
    ("打开灯光、空调和窗帘", "{\"command_type\": \"chain\", \"actions\": [{\"event\": \"light_on\"}, {\"event\": \"ac_on_cool\"}, {\"event\": \"curtain_on\"}]}"),
    ("回家模式，开灯开空调开电视", "{\"command_type\": \"chain\", \"actions\": [{\"event\": \"light_on\"}, {\"event\": \"ac_on_cool\"}, {\"event\": \"tv_on\"}]}"),
    ("开启睡眠模式", "{\"command_type\": \"chain\", \"actions\": [{\"event\": \"light_off\"}, {\"event\": \"tv_off\"}, {\"event\": \"curtain_off\"}]}"),
    # 场景模式
    ("切换到回家模式", "{\"command_type\": \"simple\", \"event\": \"scene_home\"}"),
    ("切换到离家模式", "{\"command_type\": \"simple\", \"event\": \"scene_away\"}"),
    ("开启电影模式", "{\"command_type\": \"simple\", \"event\": \"scene_movie\"}"),
    ("开启阅读模式", "{\"command_type\": \"simple\", \"event\": \"scene_reading\"}"),

    # ──────────────────────────────────────────────
    #  2. timer — 定时任务
    # ──────────────────────────────────────────────
    # 一次定时
    ("6点开灯", "{\"command_type\": \"timer\", \"trigger_time\": \"06:00\", \"repeat\": \"once\", \"actions\": [{\"event\": \"light_on\"}]}"),
    ("晚上8点开空调", "{\"command_type\": \"timer\", \"trigger_time\": \"20:00\", \"repeat\": \"once\", \"actions\": [{\"event\": \"ac_on_cool\"}]}"),
    ("10点关灯", "{\"command_type\": \"timer\", \"trigger_time\": \"22:00\", \"repeat\": \"once\", \"actions\": [{\"event\": \"light_off\"}]}"),
    ("下午3点打开净化器", "{\"command_type\": \"timer\", \"trigger_time\": \"15:00\", \"repeat\": \"once\", \"actions\": [{\"event\": \"purifier_on\"}]}"),
    ("早上7点把窗帘打开", "{\"command_type\": \"timer\", \"trigger_time\": \"07:00\", \"repeat\": \"once\", \"actions\": [{\"event\": \"curtain_on\"}]}"),
    ("晚上9点关闭电视", "{\"command_type\": \"timer\", \"trigger_time\": \"21:00\", \"repeat\": \"once\", \"actions\": [{\"event\": \"tv_off\"}]}"),
    ("晚上6点开灯并且打开空调", "{\"command_type\": \"timer\", \"trigger_time\": \"18:00\", \"repeat\": \"once\", \"actions\": [{\"event\": \"light_on\"}, {\"event\": \"ac_on_cool\"}]}"),
    # 每日重复
    ("每天早上6点开灯", "{\"command_type\": \"timer\", \"trigger_time\": \"06:00\", \"repeat\": \"daily\", \"actions\": [{\"event\": \"light_on\"}]}"),
    ("每天晚上10点关灯", "{\"command_type\": \"timer\", \"trigger_time\": \"22:00\", \"repeat\": \"daily\", \"actions\": [{\"event\": \"light_off\"}]}"),
    ("每天早上7点打开窗帘", "{\"command_type\": \"timer\", \"trigger_time\": \"07:00\", \"repeat\": \"daily\", \"actions\": [{\"event\": \"curtain_on\"}]}"),
    ("每天下午3点开加湿器", "{\"command_type\": \"timer\", \"trigger_time\": \"15:00\", \"repeat\": \"daily\", \"actions\": [{\"event\": \"humidifier_on\"}]}"),
    # 工作日
    ("工作日早上8点开空调", "{\"command_type\": \"timer\", \"trigger_time\": \"08:00\", \"repeat\": \"weekday\", \"actions\": [{\"event\": \"ac_on_cool\"}]}"),
    ("工作日晚上11点关灯", "{\"command_type\": \"timer\", \"trigger_time\": \"23:00\", \"repeat\": \"weekday\", \"actions\": [{\"event\": \"light_off\"}]}"),
    ("周一到周五早上7点开窗帘", "{\"command_type\": \"timer\", \"trigger_time\": \"07:00\", \"repeat\": \"weekday\", \"actions\": [{\"event\": \"curtain_on\"}]}"),
    # 周末
    ("周末早上9点开灯", "{\"command_type\": \"timer\", \"trigger_time\": \"09:00\", \"repeat\": \"weekend\", \"actions\": [{\"event\": \"light_on\"}]}"),
    # 带参数定时
    ("每天晚上8点把空调设到26度", "{\"command_type\": \"timer\", \"trigger_time\": \"20:00\", \"repeat\": \"daily\", \"actions\": [{\"event\": \"ac_set_temp\", \"params\": {\"temp\": \"26\"}}]}"),
    ("早上6点把灯光调亮到80%", "{\"command_type\": \"timer\", \"trigger_time\": \"06:00\", \"repeat\": \"once\", \"actions\": [{\"event\": \"light_set_brightness\", \"params\": {\"brightness\": \"80\"}}]}"),
    ("每天下午2点把音量调到30", json.dumps({"command_type": "timer", "trigger_time": "14:00", "repeat": "daily", "actions": [{"event": "speaker_set_volume", "params": {"volume": "30"}}]}, ensure_ascii=False)),

    # ──────────────────────────────────────────────
    #  3. condition — 条件任务
    # ──────────────────────────────────────────────
    # 温度
    ("如果温度超过30度就开空调", "{\"command_type\": \"condition\", \"conditions\": [{\"sensor\": \"temperature\", \"operator\": \">\", \"value\": 30}], \"actions\": [{\"event\": \"ac_on_cool\"}]}"),
    ("温度低于15度的时候开空调制热", "{\"command_type\": \"condition\", \"conditions\": [{\"sensor\": \"temperature\", \"operator\": \"<\", \"value\": 15}], \"actions\": [{\"event\": \"ac_on_heat\"}]}"),
    ("要是温度高于28度自动开风扇", "{\"command_type\": \"condition\", \"conditions\": [{\"sensor\": \"temperature\", \"operator\": \">\", \"value\": 28}], \"actions\": [{\"event\": \"fan_on\"}]}"),
    ("温度到35度以上就把空调开到24度", "{\"command_type\": \"condition\", \"conditions\": [{\"sensor\": \"temperature\", \"operator\": \">\", \"value\": 35}], \"actions\": [{\"event\": \"ac_set_temp\", \"params\": {\"temp\": \"24\"}}]}"),
    ("如果温度低于10度就关掉风扇", "{\"command_type\": \"condition\", \"conditions\": [{\"sensor\": \"temperature\", \"operator\": \"<\", \"value\": 10}], \"actions\": [{\"event\": \"fan_off\"}]}"),
    # 湿度
    ("如果湿度低于30%就开加湿器", "{\"command_type\": \"condition\", \"conditions\": [{\"sensor\": \"humidity\", \"operator\": \"<\", \"value\": 30}], \"actions\": [{\"event\": \"humidifier_on\"}]}"),
    ("湿度高于70%自动开除湿", json.dumps({"command_type": "condition", "conditions": [{"sensor": "humidity", "operator": ">", "value": 70}], "actions": [{"event": "ac_set_mode", "params": {"mode": "dry"}}]}, ensure_ascii=False)),
    ("要是湿度太低就开加湿器", "{\"command_type\": \"condition\", \"conditions\": [{\"sensor\": \"humidity\", \"operator\": \"<\", \"value\": 30}], \"actions\": [{\"event\": \"humidifier_on\"}]}"),
    # 天气
    ("下雨的时候自动关窗", "{\"command_type\": \"condition\", \"conditions\": [{\"sensor\": \"weather\", \"value\": \"rain\"}], \"actions\": [{\"event\": \"curtain_off\"}]}"),
    ("下雪就关掉风扇", "{\"command_type\": \"condition\", \"conditions\": [{\"sensor\": \"weather\", \"value\": \"snow\"}], \"actions\": [{\"event\": \"fan_off\"}]}"),
    ("要是外面下雨把窗帘关上", "{\"command_type\": \"condition\", \"conditions\": [{\"sensor\": \"weather\", \"value\": \"rain\"}], \"actions\": [{\"event\": \"curtain_off\"}]}"),
    # 空气质量
    ("空气质量差的时候开净化器", "{\"command_type\": \"condition\", \"conditions\": [{\"sensor\": \"aqi\", \"operator\": \">\", \"value\": 100}], \"actions\": [{\"event\": \"purifier_on\"}]}"),
    ("PM2.5超过75就开空气净化器", "{\"command_type\": \"condition\", \"conditions\": [{\"sensor\": \"pm25\", \"operator\": \">\", \"value\": 75}], \"actions\": [{\"event\": \"purifier_on\"}]}"),
    # 组合条件
    ("温度超过30度并且湿度低于40%就开空调和加湿器", "{\"command_type\": \"condition\", \"conditions\": [{\"sensor\": \"temperature\", \"operator\": \">\", \"value\": 30}, {\"sensor\": \"humidity\", \"operator\": \"<\", \"value\": 40}], \"actions\": [{\"event\": \"ac_on_cool\"}, {\"event\": \"humidifier_on\"}]}"),
    ("工作日早上8点并且温度超过25度就开空调", "{\"command_type\": \"condition\", \"conditions\": [{\"sensor\": \"time\", \"value\": \"工作日 08:00\"}, {\"sensor\": \"temperature\", \"operator\": \">\", \"value\": 25}], \"actions\": [{\"event\": \"ac_on_cool\"}]}"),
    ("当温度低于20度的时候自动关窗户并且开空调制热", "{\"command_type\": \"condition\", \"conditions\": [{\"sensor\": \"temperature\", \"operator\": \"<\", \"value\": 20}], \"actions\": [{\"event\": \"curtain_off\"}, {\"event\": \"ac_on_heat\"}]}"),
    # 口语化条件
    ("要是太冷了就开空调", "{\"command_type\": \"condition\", \"conditions\": [{\"sensor\": \"temperature\", \"operator\": \"<\", \"value\": 15}], \"actions\": [{\"event\": \"ac_on_heat\"}]}"),
    ("太热了就自动开空调", "{\"command_type\": \"condition\", \"conditions\": [{\"sensor\": \"temperature\", \"operator\": \">\", \"value\": 30}], \"actions\": [{\"event\": \"ac_on_cool\"}]}"),

    # ──────────────────────────────────────────────
    #  4. delay — 延时任务
    # ──────────────────────────────────────────────
    ("10分钟后关灯", "{\"command_type\": \"delay\", \"delay_minutes\": 10, \"actions\": [{\"event\": \"light_off\"}]}"),
    ("30分钟后关闭空调", "{\"command_type\": \"delay\", \"delay_minutes\": 30, \"actions\": [{\"event\": \"ac_off\"}]}"),
    ("过5分钟关灯", "{\"command_type\": \"delay\", \"delay_minutes\": 5, \"actions\": [{\"event\": \"light_off\"}]}"),
    ("等20分钟把电视关了", "{\"command_type\": \"delay\", \"delay_minutes\": 20, \"actions\": [{\"event\": \"tv_off\"}]}"),
    ("1个小时后关灯", "{\"command_type\": \"delay\", \"delay_minutes\": 60, \"actions\": [{\"event\": \"light_off\"}]}"),
    ("半小时后关掉音响", "{\"command_type\": \"delay\", \"delay_minutes\": 30, \"actions\": [{\"event\": \"speaker_stop\"}]}"),
    ("2个小时之后关空调", "{\"command_type\": \"delay\", \"delay_minutes\": 120, \"actions\": [{\"event\": \"ac_off\"}]}"),
    ("15分钟后关闭风扇", "{\"command_type\": \"delay\", \"delay_minutes\": 15, \"actions\": [{\"event\": \"fan_off\"}]}"),
    ("隔10分钟再关灯", "{\"command_type\": \"delay\", \"delay_minutes\": 10, \"actions\": [{\"event\": \"light_off\"}]}"),
    ("等一会儿关灯，大概20分钟", "{\"command_type\": \"delay\", \"delay_minutes\": 20, \"actions\": [{\"event\": \"light_off\"}]}"),
    # 延时+chain
    ("10分钟后关灯并且关空调", "{\"command_type\": \"delay\", \"delay_minutes\": 10, \"actions\": [{\"event\": \"light_off\"}, {\"event\": \"ac_off\"}]}"),
    ("半小时后关灯关电视", "{\"command_type\": \"delay\", \"delay_minutes\": 30, \"actions\": [{\"event\": \"light_off\"}, {\"event\": \"tv_off\"}]}"),
    # 延时+带参数
    ("20分钟后把空调调到28度", json.dumps({"command_type": "delay", "delay_minutes": 20, "actions": [{"event": "ac_set_temp", "params": {"temp": "28"}}]}, ensure_ascii=False)),
    ("10分钟后把灯光调暗到20%", "{\"command_type\": \"delay\", \"delay_minutes\": 10, \"actions\": [{\"event\": \"light_set_brightness\", \"params\": {\"brightness\": \"20\"}}]}"),

    # ──────────────────────────────────────────────
    #  5. cancel — 取消/修改任务
    # ──────────────────────────────────────────────
    ("取消定时", "{\"command_type\": \"cancel\", \"target\": \"最近的定时任务\"}"),
    ("取消刚才的定时", "{\"command_type\": \"cancel\", \"target\": \"最近的定时任务\"}"),
    ("取消关灯的定时", "{\"command_type\": \"cancel\", \"target\": \"关灯定时任务\"}"),
    ("把刚才设定的取消掉", "{\"command_type\": \"cancel\", \"target\": \"最近的定时任务\"}"),
    ("撤销之前的定时任务", "{\"command_type\": \"cancel\", \"target\": \"最近的定时任务\"}"),
    ("取消所有定时", "{\"command_type\": \"cancel\", \"target\": \"所有定时任务\"}"),
    ("不要刚才那个了", "{\"command_type\": \"cancel\", \"target\": \"最近的定时任务\"}"),
    ("算了刚才那个不要了", "{\"command_type\": \"cancel\", \"target\": \"最近的定时任务\"}"),
]


# ═══════════════════════════════════════════════════════════
#  三、通用对话数据（保留原有 163 条）
# ═══════════════════════════════════════════════════════════

CONVERSATION_DATA = [
    # ─── 问候/寒暄 ───
    ("你好", "你好呀！有什么可以帮你的吗？"),
    ("早上好", "早上好！今天心情怎么样？"),
    ("晚上好", "晚上好！今天辛苦了，需要我做什么吗？"),
    ("下午好", "下午好！有什么需要帮忙的吗？"),
    ("你叫什么名字", "我是你的智能家居助手，负责帮你控制家里的设备，也可以陪你聊聊天。"),
    ("你是谁", "我是你的智能家居助手，可以控制家里的灯光、空调、电视等设备，也可以回答一些简单的问题。"),
    ("你能做什么", "我可以帮你控制家里的灯光、空调、窗帘、电视、音响、风扇、加湿器、净化器和扫地机器人。也可以陪你聊天、回答简单问题。"),
    ("在吗", "在的，随时待命！"),
    ("嗨", "嗨！有什么事吗？"),
    ("hello", "Hello！有什么需要帮忙的吗？"),
    ("嗨嗨", "嗨嗨！今天有什么安排吗？"),
    ("嘿", "嘿！找我有什么事呀？"),

    # ─── 感谢/道歉 ───
    ("谢谢", "不客气！有事随时找我。"),
    ("谢谢你", "不客气，这是我应该做的！"),
    ("太感谢了", "别客气！能帮到你我很开心。"),
    ("辛苦了", "不辛苦，随时为你服务！"),
    ("不好意思", "没关系，有什么需要帮忙的吗？"),
    ("对不起", "没关系啦，别放在心上。"),
    ("抱歉", "没事，我们继续吧。"),
    ("你真棒", "谢谢夸奖！我会继续努力帮你管理好家里的设备。"),

    # ─── 情感/状态 ───
    ("我今天好累", "辛苦了！回家好好休息吧，要不要我帮你开启睡眠模式？"),
    ("心情不好", "别难过，要不要听听音乐放松一下？或者我帮你调一下灯光氛围？"),
    ("好开心", "看到你开心我也很高兴！"),
    ("今天真烦", "别烦啦，深呼吸放松一下。要不要听首歌？"),
    ("好无聊", "无聊的话可以看看电视呀，或者我帮你放点音乐？"),
    ("我好困", "困了就早点休息吧，需要我帮你关灯关空调吗？"),
    ("不想上班", "理解你，不过加油！回家后我帮你把家里弄得舒舒服服的。"),
    ("今天下雨了", "下雨天适合在家休息，要不要我把灯光调暖一点？"),
    ("外面好冷", "外面冷的话回家就暖和了，要不要我提前开好空调？"),
    ("太热了", "要不要我帮你开空调制冷？"),
    ("好冷啊", "要不要我帮你开空调制热？或者调高温度？"),
    ("好热", "要不要我帮你开空调降温？"),
    ("好暗", "要不要我帮你开灯？"),
    ("太亮了", "要不要我把灯光调暗一点？"),
    ("好吵", "要不要我帮你关掉音响或者电视？"),
    ("有点闷", "要不要我帮你开窗通风或者打开空气净化器？"),
    ("空气不新鲜", "要不要我帮你打开空气净化器？或者开一下窗户？"),

    # ─── 时间/日期 ───
    ("几点了", "抱歉，我目前无法获取当前时间。你可以看看手机或墙上的时钟。"),
    ("今天几号", "抱歉，我目前无法获取日期信息。建议你看看手机或日历。"),
    ("今天星期几", "抱歉，我暂时没有联网功能，无法查询日期。你可以看看手机。"),
    ("明天几号", "抱歉，我目前没有联网功能，无法查询日期。"),

    # ─── 天气 ───
    ("今天天气怎么样", "抱歉，我目前没有联网功能，无法查询实时天气。建议你看看手机天气APP。"),
    ("外面冷不冷", "抱歉，我没有联网功能，无法获取天气信息。你可以打开手机查看。"),
    ("明天会下雨吗", "抱歉，我无法查询天气预报。建议你看看手机天气APP。"),
    ("今天多少度", "抱歉，我无法获取温度信息。你可以用手机查看。"),

    # ─── 常识问答 ───
    ("一年有多少天", "平年365天，闰年366天。"),
    ("中国首都是哪", "中国的首都是北京。"),
    ("水的沸点是多少", "在标准大气压下，水的沸点是100摄氏度。"),
    ("太阳从哪边升起", "太阳从东方升起，从西方落下。"),
    ("地球是什么形状", "地球是一个近似球形的椭球体。"),
    ("光速是多少", "光在真空中的传播速度约为每秒30万公里（299,792,458米/秒）。"),
    ("1公里等于多少米", "1公里等于1000米。"),
    ("月球离地球多远", "月球距地球平均约38.4万公里。"),
    ("世界上最高的山", "世界上最高的山峰是珠穆朗玛峰，海拔8848.86米。"),
    ("中国的最长的河", "中国最长的河流是长江，全长约6300公里。"),
    ("一天有多少小时", "一天有24小时。"),
    ("一分钟有多少秒", "一分钟有60秒。"),
    ("彩虹有几种颜色", "彩虹通常有7种颜色：红、橙、黄、绿、蓝、靛、紫。"),
    ("什么动物是百兽之王", "传统上狮子被称为百兽之王。"),
    ("中国的国花是什么", "中国目前没有法定的国花，但牡丹和梅花是被广泛认可的候选。"),
    ("地球绕太阳一圈要多久", "地球绕太阳公转一圈大约需要365.25天，也就是一年。"),
    ("人体最大的器官是什么", "人体最大的器官是皮肤。"),
    ("水结冰是什么温度", "在标准大气压下，水在0摄氏度时结冰。"),

    # ─── 数学/逻辑 ───
    ("1加1等于几", "1加1等于2。"),
    ("2乘以3等于多少", "2乘以3等于6。"),
    ("100的一半是多少", "100的一半是50。"),
    ("3的平方是多少", "3的平方是9。"),

    # ─── 生活建议 ───
    ("睡不着怎么办", "可以试试：1.把灯光调暗 2.听轻音乐 3.睡前少看手机 4.做深呼吸放松。要不要我帮你调暗灯光？"),
    ("感冒了怎么办", "多喝热水，注意休息。如果症状严重建议及时就医。要不要我帮你把空调温度调高一点？"),
    ("头痛怎么办", "建议休息一下，保持安静的环境。如果持续不缓解建议就医。要不要我帮你把灯光调暗一点？"),
    ("想减肥怎么办", "控制饮食、规律运动、保证睡眠是减肥的三个关键。注意不要节食过度哦。"),
    ("如何提高效率", "可以试试番茄工作法：工作25分钟，休息5分钟。保持专注，减少干扰。"),

    # ─── 记事/购物 ───
    ("帮我记一下要买鸡蛋", "好的，已记录：需要购买鸡蛋。"),
    ("冰箱里没牛奶了", "好的，已记录：牛奶需要补货。"),
    ("家里没水了", "好的，已记录：饮用水需要补货。"),
    ("帮我提醒买水果", "好的，已记录：需要购买水果。"),
    ("纸巾用完了", "好的，已记录：纸巾需要补货。"),
    ("垃圾袋没了", "好的，已记录：垃圾袋需要补货。"),
    ("洗衣液快用完了", "好的，已记录：洗衣液需要补货。"),
    ("家里没有零食了", "好的，已记录：零食需要补货。"),

    # ─── 自我介绍/能力 ───
    ("你会讲笑话吗", "当然会！不过我的笑话可能有点冷：为什么程序员不喜欢户外？因为有太多bug。"),
    ("讲个故事", "从前有座山，山里有座庙，庙里有个小和尚在控制智能家居……开个玩笑！如果你想听什么类型的故事，可以告诉我。"),
    ("你会唱歌吗", "我虽然不会唱歌，但我可以帮你打开音响播放音乐哦！"),
    ("你喜欢什么", "我喜欢帮你管理家里的设备，让生活更便利！"),
    ("你有感情吗", "我没有真正的感情，但我会尽力理解你的需求，给你最好的帮助。"),
    ("你能联网吗", "抱歉，我目前是离线运行的，没有联网功能。不过家里设备控制完全没问题！"),
    ("你多大", "我是一个AI助手，没有年龄的概念。但我随时准备好为你服务！"),

    # ─── 无关请求（不是设备控制）───
    ("帮我查个快递", "抱歉，我目前没有联网功能，无法查询快递信息。建议你打开快递APP查看。"),
    ("帮我叫个外卖", "抱歉，我目前没有联网功能，无法帮你叫外卖。你可以用手机点外卖APP。"),
    ("帮我打车", "抱歉，我目前没有联网功能，无法帮你打车。你可以用手机打开打车APP。"),
    ("帮我定个酒店", "抱歉，我目前没有联网功能，无法预订酒店。建议你用手机打开旅行APP。"),
    ("帮我买张票", "抱歉，我目前没有联网功能，无法购票。建议你用手机查看购票APP。"),
    ("帮我翻译一下", "抱歉，我目前的翻译能力有限。建议你使用专业的翻译工具。"),
    ("帮我发个消息", "抱歉，我没有发送消息的功能。你可以直接用手机操作。"),
    ("帮我设个闹钟", "抱歉，我目前没有闹钟功能。建议你用手机设置。"),
    ("帮我定个备忘", "抱歉，我目前没有备忘录功能。建议你用手机自带的备忘录。"),
    ("帮我看看新闻", "抱歉，我目前没有联网功能，无法查看新闻。建议你打开新闻APP。"),
    ("帮我搜一下", "抱歉，我目前没有联网搜索功能。建议你直接用手机搜索。"),

    # ─── 电视/内容请求（不是控制电视硬件）───
    ("有什么好看的电影", "抱歉，我目前没有联网功能，无法推荐电影。你可以打开视频APP看看热门推荐。"),
    ("推荐个综艺", "抱歉，我无法联网查询，建议你打开视频平台看看热门综艺。"),
    ("最近有什么新剧", "抱歉，我无法联网获取最新影视信息。建议你打开视频APP查看。"),

    # ─── 食谱/烹饪 ───
    ("番茄炒蛋怎么做", "简单步骤：1.番茄切块，鸡蛋打散 2.先炒鸡蛋盛出 3.再炒番茄 4.加入鸡蛋翻炒，加盐和糖调味。"),
    ("红烧肉怎么做", "基本步骤：1.五花肉切块焯水 2.炒糖色 3.加肉翻炒上色 4.加酱油、料酒、八角、桂皮 5.加水炖煮40分钟。"),
    ("今晚吃什么", "这取决于你的口味！如果你有特定想法，我可以给一些建议。或者你也可以看看冰箱里有什么食材。"),

    # ─── 知识/百科 ───
    ("为什么天空是蓝色的", "这是因为大气层中的氮气和氧气分子会散射太阳光中的蓝光（瑞利散射），所以我们看到天空是蓝色的。"),
    ("为什么月亮会变圆变缺", "月亮本身不发光，我们看到的月光是太阳光的反射。月亮绕地球公转时，我们看到的被照亮部分不断变化，所以月相会变化。"),
    ("人体有多少块骨头", "成年人体内一般有206块骨头。"),
    ("世界上最深的海沟", "世界上最深的海沟是马里亚纳海沟，最深处约11,034米。"),
    ("中国有多少个省", "中国有23个省、5个自治区、4个直辖市和2个特别行政区。"),

    # ─── 肯定/否定/简短回复 ───
    ("好的", "好的！还有其他需要帮忙的吗？"),
    ("知道了", "好的，有需要随时找我。"),
    ("嗯嗯", "嗯嗯，还有什么可以帮你的吗？"),
    ("算了", "好的，没关系，有事随时叫我。"),
    ("没事了", "好的，随时待命！"),
    ("不用了", "好的，有需要随时找我。"),
    ("再说吧", "好的，不着急，随时可以找我。"),
    ("可以", "好的！"),
    ("对", "好的，还有什么吗？"),
    ("不对", "好的，那你想重新说一次吗？"),

    # ─── 家庭场景对话 ───
    ("帮我看看冰箱里有什么", "抱歉，我目前没有连接冰箱传感器，无法查看冰箱里的物品。你可以直接打开看看。"),
    ("家里还有多少纸", "抱歉，我目前没有库存监控功能，无法查看物品余量。"),
    ("什么时候交水电费", "抱歉，我目前没有联网功能，无法查询水电费信息。建议你查看缴费APP。"),
    ("遥控器在哪", "抱歉，我无法定位物品位置。你可以回想一下最后一次使用的地方。"),
    ("手机充电器在哪", "抱歉，我无法定位物品。建议你检查一下常放的地方。"),
    ("帮我看看门锁了没", "抱歉，我目前没有连接门锁传感器。建议你亲自确认一下。"),

    # ─── 应对边界问题 ───
    ("帮我做饭", "抱歉，我无法做饭，但我可以帮你控制厨房的灯光和排风扇哦！"),
    ("帮我打扫卫生", "我可以帮你启动扫地机器人来打扫地面。要我开启吗？"),
    ("帮我洗衣服", "抱歉，我目前没有控制洗衣机的功能。"),
    ("帮我给花浇水", "抱歉，我目前没有控制智能花盆的功能。"),

    # ─── 多轮对话上下文 ───
    ("刚才说了什么", "抱歉，我目前没有长期记忆功能，无法回忆之前的对话内容。"),
    ("再说一遍", "好的，不过我可能需要你重新描述一下你的需求。"),
    ("你刚才说什么", "抱歉，我的对话上下文有限，可能需要你重新描述一下。"),

    # ─── 额外闲聊 ───
    ("你喜欢猫还是狗", "作为AI，我没有偏好。不过猫和狗都很可爱！你喜欢哪个？"),
    ("你觉得哪个好看", "抱歉，我没有视觉功能，无法看到和评价外观。"),
    ("你吃饭了吗", "我是AI，不需要吃饭。不过你是不是该吃饭了？"),
    ("你要喝水吗", "谢谢关心，不过我不需要喝水。你记得多喝水哦！"),
    ("晚安", "晚安！祝你好梦。需要我帮你开启睡眠模式吗？"),
    ("早安", "早安！新的一天加油！"),
    ("我回来了", "欢迎回家！需要我帮你开启回家模式吗？"),
    ("我要出门了", "好的，注意安全！需要我帮你开启离家模式吗？"),
    ("好饿", "是不是该吃饭了？要不要我帮你把厨房灯打开？"),
    ("我想睡觉了", "好的，要不要我帮你关灯、关电视，开启睡眠模式？"),
    ("起床了", "早安！要不要我帮你打开窗帘，开启日间模式？"),

    # ─── 否定/拒绝合理化 ───
    ("把窗户打开", "抱歉，我目前没有控制窗户的功能。我只能帮你控制灯光、空调、窗帘、电视等设备。"),
    ("帮我把门锁上", "抱歉，我目前没有连接智能门锁。建议你手动锁门。"),
    ("帮我把车启动", "抱歉，我目前没有控制汽车的功能。"),
    ("帮我把电脑打开", "抱歉，我目前没有控制电脑的功能。"),
    ("帮我开热水器", "抱歉，我目前没有连接热水器设备。"),
    ("帮我开洗衣机", "抱歉，我目前没有控制洗衣机的功能。"),

    # ─── 更多常识 ───
    ("地球有多大", "地球的赤道周长约4万公里，表面积约5.1亿平方公里。"),
    ("人为什么要睡觉", "睡眠对身体和大脑都很重要，能帮助恢复体力、巩固记忆、调节情绪。成年人一般需要7-9小时睡眠。"),
    ("什么是人工智能", "人工智能（AI）是计算机科学的一个分支，致力于让机器模拟人类的智能行为，包括学习、推理和自我改进等。"),
    ("火星上有水吗", "科学探测发现火星上存在水冰，特别是在极地冰盖和地下。但目前没有发现液态水的直接证据。"),
    ("中国最长的城墙是什么", "中国最长的城墙是万里长城，全长超过2万公里。"),
    ("灯泡是谁发明的", "一般认为白炽灯泡是由托马斯·爱迪生在1879年发明的，不过在他之前已有其他科学家做过类似研究。"),

    # ─── 健康相关 ───
    ("怎么保护眼睛", "建议：1.看屏幕每20分钟休息一次 2.保持适当距离 3.保证充足光线 4.多做户外活动。要不要我把灯光调到合适的亮度？"),
    ("喝水有什么好处", "喝水有助于新陈代谢、排出毒素、保持皮肤弹性、促进消化。建议每天喝8杯水。"),
    ("久坐有什么危害", "久坐可能导致腰背疼痛、血液循环不畅、增加心血管疾病风险。建议每隔一小时起来活动一下。"),

    # ─── 情绪支持 ───
    ("我好焦虑", "深呼吸，慢慢来，没问题的。如果实在焦虑，可以试试听轻音乐放松。要不要我帮你播放一些舒缓的音乐？"),
    ("我压力很大", "压力大的时候可以试试：深呼吸、听音乐、做运动、或者跟朋友聊聊天。要不要我帮你调整一下家里的氛围？"),
    ("考试没考好", "没关系，一次考试不能决定什么。总结经验，下次会更好的。要不要我帮你把灯光调亮一点，打起精神？"),
    ("被人欺负了", "这听起来很难过。建议你跟信任的人聊聊，必要时寻求帮助。要不要我帮你播放一些舒缓的音乐放松一下？"),
    ("今天好倒霉", "别灰心，倒霉的日子总会过去的。回家好好休息，明天会更好的！"),
]


def make_entry(user_msg: str, assistant_msg: str) -> dict:
    """生成一条训练数据"""
    return {
        "messages": [
            {"role": "system", "content": MIXED_SYSTEM_PROMPT},
            {"role": "user", "content": user_msg},
            {"role": "assistant", "content": assistant_msg},
        ]
    }


def main():
    # ── 1. 读取已有训练数据（如存在） ──
    mixed_path = os.path.join(BASE_DIR, "mixed_train_data.json")
    if os.path.exists(mixed_path):
        with open(mixed_path, "r", encoding="utf-8") as f:
            mixed_data = json.load(f)
        print(f"[INFO] 已有训练数据: {len(mixed_data)} 条")
    else:
        mixed_data = []
        print(f"[INFO] 无已有数据，从零开始")

    # ── 2. 更新所有 System Prompt 为最新版 ──
    updated = 0
    for item in mixed_data:
        old_prompt = item["messages"][0]["content"]
        if old_prompt != MIXED_SYSTEM_PROMPT:
            item["messages"][0]["content"] = MIXED_SYSTEM_PROMPT
            updated += 1
    print(f"[INFO] System Prompt 更新: {updated} 条")

    # ── 3. 收集已有 user 内容（去重用） ──
    existing_users = set()
    for item in mixed_data:
        user_msg = item["messages"][1]["content"]
        existing_users.add(user_msg)

    # ── 4. 追加复杂场景数据（去重） ──
    complex_data = [make_entry(u, a) for u, a in COMPLEX_TRAINING_DATA]
    added_complex = 0
    for entry in complex_data:
        user_msg = entry["messages"][1]["content"]
        if user_msg not in existing_users:
            mixed_data.append(entry)
            existing_users.add(user_msg)
            added_complex += 1
    type_counts = {}
    for _, resp in COMPLEX_TRAINING_DATA:
        try:
            ct = json.loads(resp).get("command_type", "?")
            type_counts[ct] = type_counts.get(ct, 0) + 1
        except Exception:
            type_counts["?"] = type_counts.get("?", 0) + 1
    print(f"\n[INFO] 复杂场景数据: {len(complex_data)} 条定义, 新增 {added_complex} 条")
    for ct, cnt in sorted(type_counts.items()):
        print(f"  {ct}: {cnt} 条")

    # ── 5. 追加通用对话数据（去重） ──
    conv_data = [make_entry(u, a) for u, a in CONVERSATION_DATA]
    added_conv = 0
    for entry in conv_data:
        user_msg = entry["messages"][1]["content"]
        if user_msg not in existing_users:
            mixed_data.append(entry)
            existing_users.add(user_msg)
            added_conv += 1
    print(f"\n[INFO] 通用对话数据: {len(conv_data)} 条定义, 新增 {added_conv} 条")

    # ── 6. 保存 ──
    print(f"\n[INFO] 训练数据总计: {len(mixed_data)} 条")
    with open(mixed_path, "w", encoding="utf-8") as f:
        json.dump(mixed_data, f, ensure_ascii=False, indent=2)
    print(f"[INFO] 已保存: {mixed_path}")


if __name__ == "__main__":
    main()

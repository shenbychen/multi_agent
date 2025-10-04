def calculator(expression: str) -> str:
    try:
        result = eval(expression)
        return str(result)
    except Exception as e:
        return f"计算错误: {e}"
import requests

def get_weather(city: str) -> str:
    # 简单城市映射
    city_coords = {
        "北京": (39.9042, 116.4074),
        "上海": (31.2304, 121.4737),
        "广州": (23.1291, 113.2644),
        "深圳": (22.5431, 114.0579)
    }

    if city not in city_coords:
        return "暂不支持该城市"

    lat, lon = city_coords[city]
    url = f"https://api.open-meteo.com/v1/forecast?latitude={lat}&longitude={lon}&current_weather=true"

    try:
        resp = requests.get(url)
        data = resp.json()
        weather = data["current_weather"]
        temp = weather["temperature"]
        wind = weather["windspeed"]
        return f"{city} 当前气温 {temp}°C，风速 {wind} km/h"
    except Exception as e:
        return f"获取天气失败: {e}"


tools = {"calculator": calculator, "get_weather": get_weather}
# user_input = "3+3"
# if any(char.isdigit() for char in user_input):  # 简单判断是否数学问题
#     result = tools["calculator"](user_input)
#     print("工具调用结果:", result)
# else:
#     print("直接用大模型回答:", user_input)
user = "北京天气"
def agent_response(user: str):
    if "天气" in user:
        for city in ["北京","上海","广州","深圳"]:
            if city in user:
                return tools["get_weather"](city)
            return "请指定城市（支持 北京/上海/广州/深圳）"
answer = agent_response(user)
print(answer)
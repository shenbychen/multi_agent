from chatglm_client import ChatGLMClient

def main():
    print("🤖 欢迎使用 ChatGLM 命令行机器人！（输入 'exit' 退出）")
    bot = ChatGLMClient()

    while True:
        user_input = input("你：")
        if user_input.lower() in ["exit", "quit", "q"]:
            print("👋 再见！")
            break

        answer = bot.ask(user_input,"你是一个历史学家")
        print("AI：", answer)

if __name__ == "__main__":
    main()

"""Клиент MCP по stdio: запускает сервер дочерним процессом и задаёт ему вопросы по одному."""
import json
import subprocess


class Client:
    def __init__(self, *command, env=None, log=None):
        self.process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                        encoding="utf-8", bufsize=1, env=env)
        self.number = 0
        self.log = log if log is not None else []        # весь обмен: (направление, строка)

    def send(self, message):
        line = json.dumps(message, ensure_ascii=False)
        self.log.append(("->", line))
        self.process.stdin.write(line + "\n")
        answer = self.process.stdout.readline()
        self.log.append(("<-", answer.rstrip("\n")))
        return json.loads(answer)

    def ask(self, method, **params):
        self.number += 1
        reply = self.send({"jsonrpc": "2.0", "id": self.number, "method": method, "params": params})
        return reply.get("result", reply.get("error"))

    def call(self, name, **arguments):
        result = self.ask("tools/call", name=name, arguments=arguments)
        if "content" not in result:                      # ошибка протокола
            return result
        return result["content"][0]["text"]

    def close(self):
        self.process.stdin.close()
        self.process.wait()

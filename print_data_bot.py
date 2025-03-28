import asyncio
import argparse
from typing import Optional
import xchange_client


class PrintNewsBot(xchange_client.XChangeClient):
    def __init__(self, host: str, username: str, password: str):
        super().__init__(host, username, password)

    async def bot_handle_news(self, news_release: dict):
        timestamp = news_release["timestamp"]
        kind = news_release["kind"]
        data = news_release["new_data"]

        print(f"\n[NEWS] Tick {timestamp} | Type: {kind}")
        if kind == "structured":
            subtype = data.get("structured_subtype")
            asset = data.get("asset")

            if subtype == "earnings":
                print(f"[STRUCTURED] APT Earnings for {asset}: {data['value']}")
            elif subtype == "signatures":
                print(f"[STRUCTURED] DLR Signature Update for {asset}: +{data['new_signatures']} (Total: {data['cumulative']})")
            else:
                print(f"[STRUCTURED] Unknown subtype: {subtype} | Data: {data}")
        else:
            print(f"[UNSTRUCTURED] MKJ News: {data}")

    async def start(self, user_interface: bool):
        if user_interface:
            self.launch_user_interface()
            asyncio.create_task(self.handle_queued_messages())

        await self.connect()


async def main(user_interface: bool):
    SERVER = "3.138.154.148:3333"
    TEAMNAME = "ucla_carnegiemellon_chicago"
    PASSWORD = "u9vsEZ!!*8"
    bot = PrintNewsBot(SERVER, TEAMNAME, PASSWORD)
    await bot.start(user_interface)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--phoenixhood", required=False, default=False, type=bool)
    args = parser.parse_args()
    asyncio.run(main(args.phoenixhood))

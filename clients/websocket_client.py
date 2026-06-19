import asyncio
import websockets

async def main():

    uri = "ws://localhost:8765"

    async with websockets.connect(uri) as websocket:

        await websocket.send(
            "Hospital A model update"
        )

        response = await websocket.recv()

        print(
            f"Server: {response}"
        )

asyncio.run(main())
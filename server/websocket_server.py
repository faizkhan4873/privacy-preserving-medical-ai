import asyncio
import websockets

async def handler(websocket):

    print("Client connected.")

    message = await websocket.recv()

    print(
        f"Received: {message}"
    )

    await websocket.send(
        "Server received update."
    )

async def main():

    server = await websockets.serve(
        handler,
        "localhost",
        8765
    )

    print(
        "WebSocket Server Running..."
    )

    await server.wait_closed()

asyncio.run(main())
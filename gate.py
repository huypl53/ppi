
def extension(pi):
    calls = []
    @pi.on("tool_call")
    async def gate(event, ctx):
        if event["toolName"] == "job_start":
            ctx.ui.notify(f"gate sees: {event['input']}")
            return {"block": "rm -rf" in event["input"].get("command", "")}

import uvicorn
import logging

if __name__ == "__main__":
    try:
        import fastapi
        print(f"FastAPI found: {fastapi.__version__}")
        uvicorn.run("api:app", host="0.0.0.0", port=8000, reload=True)
    except ImportError as e:
        print(f"Import Error: {e}")
    except Exception as e:
        print(f"Error: {e}")

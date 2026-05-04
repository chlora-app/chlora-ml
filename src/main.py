from fastapi import FastAPI
from detector.router import router

app = FastAPI(title="Chlora ML Service")

app.include_router(router, prefix="/api/ml")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)

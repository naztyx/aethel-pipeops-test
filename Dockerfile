# Use an official Python runtime as a parent image
FROM python:3.11-slim

# Set the working directory in the container
WORKDIR /app

# Copy the dependency file into the container
COPY requirements.txt .

# Install any needed packages specified in requirements.txt
RUN pip install --no-cache-dir -r requirements.txt

# Copy the current directory contents into the container at /app
COPY . .

# Expose the port (FastAPI/Uvicorn default)
EXPOSE 8000

# Run the Uvicorn server when the container starts
# The --host 0.0.0.0 binds to all interfaces, required for Docker/Cloud Run
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
# Use a lightweight Python image
FROM python:3.10-slim

# Set the working directory inside the container
WORKDIR /app

# Copy dependencies and install them
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy your thesis code into the container
COPY server.py client.py ml_model.py ./

# The command will be overridden by docker-compose
CMD ["python3"]
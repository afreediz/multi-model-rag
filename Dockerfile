# Use Ubuntu as base image for better Ollama compatibility
FROM ubuntu:22.04

# Set environment variables
ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1
ENV OLLAMA_HOST=0.0.0.0

# Install system dependencies
RUN apt-get update && apt-get install -y \
    python3 \
    python3-pip \
    python3-venv \
    curl \
    wget \
    ca-certificates \
    && rm -rf /var/lib/apt/lists/*

# Create a symbolic link for python
RUN ln -s /usr/bin/python3 /usr/bin/python

# Set working directory
WORKDIR /app

# Copy requirements file
COPY requirements.txt .

# Install Python dependencies
RUN pip3 install --no-cache-dir -r requirements.txt

# Install Ollama
RUN curl -fsSL https://ollama.ai/install.sh | sh

# Copy your project files
COPY . .

# Create a startup script
RUN echo '#!/bin/bash\n\
# Start Ollama server in background\n\
ollama serve &\n\
\n\
# Wait for Ollama to be ready\n\
echo "Waiting for Ollama to start..."\n\
while ! curl -s http://localhost:11434/api/tags >/dev/null 2>&1; do\n\
    sleep 1\n\
done\n\
\n\
# Pull llama3 model\n\
echo "Pulling llama3 model..."\n\
ollama pull llama3\n\
\n\
# Start your Python application\n\
echo "Starting Python application..."\n\
python project/main.py' > /app/start.sh

# Make the startup script executable
RUN chmod +x /app/start.sh

# Expose ports
# Port 8000 for your API
# Port 11434 for Ollama API (in case you need it)
EXPOSE 8000 11434

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=60s --retries=3 \
    CMD curl -f http://localhost:8000 || exit 1

# Run the startup script
CMD ["/app/start.sh"]
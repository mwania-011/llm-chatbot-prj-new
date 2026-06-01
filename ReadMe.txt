[Counseling Chatbot Project - Execution Guide for Windows]

This guide explains how to set up the environment using only the terminal, without visiting any websites.

1. Install Ollama (via Terminal)
   - Run 'PowerShell' or 'Command Prompt' (CMD) as an Administrator.
   - Enter the following command to install Ollama:
     > winget install ollama
   - Once the installation is complete, close and restart your terminal.

2. Download AI Model
   - Enter the following command to download the model:
     > ollama run gemma2
   - (After the download finishes and the chat prompt appears, type '/exit' to leave.)

3. Install Python Libraries
   - Navigate to the project folder in your terminal and run:
     > pip install flask requests

4. Run Server & Access
   - Start the server:
     > python app.py
   - Access the web UI: 
     Open your browser and go to http://localhost:8000

* Note: For Mac users, the port is set to 8000 to avoid conflicts with AirPlay.
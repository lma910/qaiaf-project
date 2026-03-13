<!-- Paste the content below directly into your README.md file -->

<h1 align="center">🎙️ Audio Deepfake Detection System</h1>

<p align="center">
  <strong>An Attention-based Convolutional Neural Network (CNN) for identifying synthetic voices.</strong>
</p>

<hr />

<h2>📖 Project Overview</h2>
<p>
This system provides a robust solution for detecting "In-the-Wild" audio deepfakes. By leveraging <b>Deep Learning</b> and <b>Digital Signal Processing (DSP)</b>, the application analyzes audio frequencies to distinguish between natural human speech and AI-generated clones.
</p>

<hr />

<h2>🧠 Model Implementation & Core Logic</h2>
<p>
The heart of the project is a <b>Convolutional Neural Network (CNN)</b> optimized with an <b>Attention Mechanism</b>. Instead of raw audio, the model processes "visual" representations of sound.
</p>

<h3>1. Feature Extraction (The "Brain" of the Input)</h3>
<p>The system uses <b>MFCC (Mel-Frequency Cepstral Coefficients)</b>. This is critical because deepfakes often have subtle inconsistencies in the "spectral envelope" that the human ear cannot hear, but a CNN can see as a pattern.</p>

<pre><code>
# Core Feature Extraction Logic
def extract_features(filepath):
    # Load audio file with Librosa
    audio, sample_rate = librosa.load(filepath, res_type='kaiser_fast') 
    
    # Generate MFCCs (The acoustic "fingerprint")
    mfccs = librosa.feature.mfcc(y=audio, sr=sample_rate, n_mfcc=40)
    
    # Normalize features to ensure model stability
    mfccs_processed = np.mean(mfccs.T, axis=0)
    return mfccs_processed
</code></pre>

<h3>2. The Inference Pipeline</h3>
<p>When a <code>.wav</code> file is uploaded, the Flask backend performs the following steps:</p>
<ul>
  <li><b>Dimensionality Expansion:</b> The model expects a 4D input <code>(Batch, Width, Height, Channels)</code>. We use <code>np.expand_dims(features, 0)</code> to simulate a batch of one.</li>
  <li><b>Softmax Prediction:</b> The model outputs a probability array. The <code>process_predictions</code> function maps these numbers to human-readable labels (Real vs. Fake).</li>
  <li><b>Confidence Scoring:</b> The UI displays a percentage (e.g., <i>"Deepfake: 97.9%"</i>) to help users understand the reliability of the result.</li>
</ul>

<hr />

<h2>🗄️ Database Architecture (MySQL)</h2>
<p>
The system uses a relational database to manage the lifecycle of an audio analysis. Below is the breakdown of the primary tables and their relationships:
</p>

<table>
  <tr>
    <th>Table Name</th>
    <th>Primary Key</th>
    <th>Description</th>
  </tr>
  <tr>
    <td><code><b>users</b></code></td>
    <td><code>user_id</code></td>
    <td>Stores registered accounts with <b>BCRYPT hashed passwords</b> for security.</td>
  </tr>
  <tr>
    <td><code><b>audio_file</b></code></td>
    <td><code>file_id</code></td>
    <td>Tracks every upload. Stores the <code>path</code>, <code>format</code>, <code>size</code>, and a <code>timestamp</code> for auditing.</td>
  </tr>
  <tr>
    <td><code><b>features</b></code></td>
    <td><code>f_id</code></td>
    <td>Stores the numerical data extracted during the MFCC process, linked via <code>file_id</code>.</td>
  </tr>
  <tr>
    <td><code><b>final_files</b></code></td>
    <td><code>final_id</code></td>
    <td>The "Result" table. Stores the <code>verification</code> hash and the final <code>status</code> of the AI analysis.</td>
  </tr>
</table>

<h3>SQL Logic Snippet</h3>
<p>The system uses <b>Foreign Keys</b> (like <code>admin_id</code> and <code>user_id</code>) to ensure data integrity, allowing administrators to track which files were uploaded by which users.</p>

<hr />

<h2>📈 Performance Metrics</h2>
<p>The model was evaluated using a 31,779-sample dataset with an 80/20 split:</p>
<ul>
  <li><b>Accuracy:</b> 97.9%</li>
  <li><b>F1-Score:</b> 98.0% (Indicates excellent balance between Precision and Recall)</li>
  <li><b>Confusion Matrix:</b> Correctly identified 3,896 deepfakes and 3,930 real voices in the test set.</li>
</ul>

<hr />

<h2>🛠️ Local Deployment</h2>
<ol>
  <li>Ensure <b>XAMPP</b> is running (Apache & MySQL).</li>
  <li>Import the SQL structure into <b>phpMyAdmin</b>.</li>
  <li>Run the Flask API: <code>python app.py</code> (Default Port: 5000).</li>
  <li>Upload a <code>.wav</code> file through the web interface to begin detection.</li>
</ol>

'use client'

import { useState } from 'react'
import { GoogleOAuthProvider, useGoogleLogin } from '@react-oauth/google'
import axios from 'axios'

const API_URL = process.env.NEXT_PUBLIC_API_URL || 'http://localhost:8000'

function ExpressMe() {
  const [sessionId, setSessionId] = useState<string | null>(null)
  const [isTraining, setIsTraining] = useState(false)
  const [isAuthenticated, setIsAuthenticated] = useState(false)
  const [prompt, setPrompt] = useState('')
  const [generatedEmail, setGeneratedEmail] = useState('')
  const [trainingStatus, setTrainingStatus] = useState('')

  const login = useGoogleLogin({
    onSuccess: async (tokenResponse) => {
      try {
        const res = await axios.post(`${API_URL}/api/auth/gmail`, {
          access_token: tokenResponse.access_token
        })
        setSessionId(res.data.session_id)
        setIsAuthenticated(true)
      } catch (error) {
        console.error('Authentication failed:', error)
      }
    },
    scope: 'https://www.googleapis.com/auth/gmail.readonly'
  })

  const startTraining = async () => {
    if (!sessionId) return
    
    setIsTraining(true)
    setTrainingStatus('Starting extraction and training...')
    
    try {
      const res = await axios.post(`${API_URL}/api/train/${sessionId}`, {
        max_emails: 500
      })
      
      if (res.data.status === 'success') {
        setTrainingStatus('Training completed successfully!')
      } else {
        setTrainingStatus(`Training failed: ${res.data.error}`)
      }
    } catch (error) {
      setTrainingStatus('Training failed')
      console.error('Training failed:', error)
    } finally {
      setIsTraining(false)
    }
  }

  const generateEmail = async () => {
    if (!sessionId || !prompt) return
    
    try {
      const res = await axios.post(`${API_URL}/api/generate/${sessionId}`, {
        prompt,
        max_tokens: 200
      })
      setGeneratedEmail(res.data.generated_text)
    } catch (error) {
      console.error('Generation failed:', error)
    }
  }

  return (
    <div className="min-h-screen bg-gradient-to-br from-blue-50 to-indigo-100 py-12 px-4 sm:px-6 lg:px-8">
      <div className="max-w-3xl mx-auto">
        <div className="text-center mb-12">
          <h1 className="text-4xl font-bold text-gray-900 mb-2">ExpressMe</h1>
          <p className="text-lg text-gray-600">AI-powered personalized email generation</p>
        </div>

        <div className="bg-white shadow-xl rounded-lg p-8">
          {!isAuthenticated ? (
            <div className="text-center">
              <h2 className="text-2xl font-semibold mb-6">Get Started</h2>
              <p className="text-gray-600 mb-8">
                Connect your Gmail account to train a personalized email writing model
              </p>
              <button
                onClick={() => login()}
                className="bg-blue-600 text-white px-8 py-3 rounded-lg hover:bg-blue-700 transition"
              >
                Connect Gmail
              </button>
            </div>
          ) : (
            <div className="space-y-8">
              {/* Training Section */}
              <div className="border-b pb-8">
                <h2 className="text-xl font-semibold mb-4">Step 1: Train Your Model</h2>
                {trainingStatus && (
                  <p className="text-sm text-gray-600 mb-4">{trainingStatus}</p>
                )}
                <button
                  onClick={startTraining}
                  disabled={isTraining}
                  className="bg-green-600 text-white px-6 py-2 rounded-lg hover:bg-green-700 transition disabled:bg-gray-400"
                >
                  {isTraining ? 'Training in Progress...' : 'Start Training'}
                </button>
                <p className="text-xs text-gray-500 mt-2">
                  This will analyze your last 500 sent emails (10-15 minutes)
                </p>
              </div>

              {/* Generation Section */}
              <div>
                <h2 className="text-xl font-semibold mb-4">Step 2: Generate Emails</h2>
                <textarea
                  value={prompt}
                  onChange={(e) => setPrompt(e.target.value)}
                  placeholder="e.g., Write an email to reschedule tomorrow's meeting"
                  className="w-full p-3 border rounded-lg mb-4"
                  rows={3}
                />
                <button
                  onClick={generateEmail}
                  disabled={!prompt}
                  className="bg-blue-600 text-white px-6 py-2 rounded-lg hover:bg-blue-700 transition disabled:bg-gray-400"
                >
                  Generate Email
                </button>

                {generatedEmail && (
                  <div className="mt-6 p-4 bg-gray-50 rounded-lg">
                    <h3 className="font-semibold mb-2">Generated Email:</h3>
                    <p className="whitespace-pre-wrap">{generatedEmail}</p>
                  </div>
                )}
              </div>
            </div>
          )}
        </div>
      </div>
    </div>
  )
}

export default function App() {
  return (
    <GoogleOAuthProvider clientId={process.env.NEXT_PUBLIC_GOOGLE_CLIENT_ID || ''}>
      <ExpressMe />
    </GoogleOAuthProvider>
  )
}
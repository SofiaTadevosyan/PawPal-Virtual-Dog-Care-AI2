"""Explain policy recommendations; optionally use locally installed Ollama.

LLM is a language interface only. It cannot change policy, reported state, or rules.
"""
import json
from urllib import request, error
from .mdp import ACTIONS, INDEX, state_from_observations


def structured_recommendation(hours_since_meal, walked_today, appears_tired, food_available, policy):
    state=state_from_observations(hours_since_meal,walked_today,appears_tired,food_available)
    action=ACTIONS[int(policy[INDEX[state]])]
    context={
      'hours_since_last_logged_meal':float(hours_since_meal),
      'walk_logged_today':bool(walked_today),
      'owner_reports_tired':bool(appears_tired),
      'food_available':bool(food_available),
      'simulated_state':state,'policy_action':action,
      'scope':'fictional teaching simulation; not a veterinary recommendation'}
    return context


def explanation(context, use_ollama=False, model='qwen3:1.7b'):
    action=context['policy_action']
    notes={'Feed':'A meal is due in the simplified scheduling model.',
           'Walk':'A walk is due and the owner has not marked the dog as tired.',
           'Rest':'The simulated policy prefers a recovery or waiting period.',
           'Restock':'The simulated food supply should be replenished first.'}
    fallback=(f"Suggested simulation action: {action}. {notes[action]} "
              'This is an educational schedule estimate, not an assessment of your dog\'s health.')
    if not use_ollama: return fallback,'template'
    payload={
      'model':model,'stream':False,'think':False,
      'messages':[{'role':'system','content':
        'You explain an educational virtual dog-care simulator to its owner. '
        'Use at most three short sentences. Do not recommend different actions; do not '
        'claim the model measures real hunger, happiness, or health. Do not give veterinary advice. '
        'Say the recommendation is based on owner-entered logs and simulation assumptions.'},
        {'role':'user','content':json.dumps(context,ensure_ascii=False)}],
      'options':{'temperature':0}}
    try:
        req=request.Request('http://127.0.0.1:11434/api/chat',
            data=json.dumps(payload).encode(),headers={'Content-Type':'application/json'})
        with request.urlopen(req,timeout=25) as response:
            data=json.load(response)
        result=data['message']['content'].strip()
        return result,'ollama'
    except (OSError, ValueError, KeyError, TimeoutError) as exc:
        return fallback + f' (Local LLM unavailable: {type(exc).__name__})','template_fallback'


def send_webhook(context, explanation_text, url):
    """Send the policy decision and Groq explanation to the n8n webhook."""
    import requests

    if not isinstance(url, str) or not url.startswith(
        ('https://', 'http://localhost:', 'http://127.0.0.1:')
    ):
        raise ValueError('Webhook URL must be HTTPS (or local HTTP for testing).')

    payload = {
        'project': 'PawPal',
        'event': 'care_recommendation',
        'simulated_state': list(context['simulated_state']),
        'action': context['policy_action'],
        'summary': explanation_text,
        'disclaimer': 'Simulation only; no real health inference.',
    }
    response = requests.post(url, json=payload, timeout=30)
    response.raise_for_status()
    return {
        'http_status': response.status_code,
        'body': response.text[:3000],
    }


def groq_explanation(context, model='openai/gpt-oss-20b'):
    """Explain, but never choose or override, the fixed RL policy action."""
    import os
    from urllib import request, error
    key = os.environ.get('GROQ_API_KEY', '').strip()
    if not key:
        return 'Groq API key is unavailable. Start Streamlit from the Terminal where GROQ_API_KEY is exported.', 'groq_error'
    payload = {
        'model': model,
        'messages': [
            {'role': 'system', 'content': (
                'You are PawPal, an assistant explaining an EDUCATIONAL simulated dog-care policy. '
                'The policy action is fixed and must not be altered. Explain the action in two short sentences. '
                'Only use the supplied owner logs and simulation state. '
                'Do not infer actual health, make medical claims, or offer veterinary advice. '
                'Say this is a simulated scheduling recommendation.'
            )},
            {'role': 'user', 'content': json.dumps(context, ensure_ascii=False)}
        ],
        'reasoning_effort': 'low',
        'max_completion_tokens': 600,
        'temperature': 0.2
    }
    import requests

    try:
        response = requests.post(
            "https://api.groq.com/openai/v1/chat/completions",
            headers={
                "Authorization": "Bearer " + key,
                "Content-Type": "application/json"
            },
            json=payload,
            timeout=60
        )

        if response.status_code != 200:
            try:
                detail = response.json().get("error", {}).get("message", "")
            except ValueError:
                detail = response.text[:300]
            return f"Groq HTTP {response.status_code}: {detail}", "groq_error"

        content = (
            response.json()["choices"][0]["message"].get("content") or ""
        ).strip()

        if not content:
            return "Groq returned an empty explanation.", "groq_error"

        return content, "groq"

    except requests.RequestException as exc:
        return f"Groq connection failed: {exc}", "groq_error"

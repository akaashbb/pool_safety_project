"""
Twilio SMS notification stub.

To enable real SMS:
  1. pip install twilio
  2. Add TWILIO_ACCOUNT_SID, TWILIO_AUTH_TOKEN, TWILIO_FROM_NUMBER,
     ALERT_SMS_TO to .env
  3. Replace the stub body below with:

     from twilio.rest import Client
     import os

     _client = None
     def _get_client():
         global _client
         if _client is None:
             _client = Client(
                 os.getenv("TWILIO_ACCOUNT_SID"),
                 os.getenv("TWILIO_AUTH_TOKEN"),
             )
         return _client

     def send_sms(event, to_number=None) -> bool:
         to = to_number or os.getenv("ALERT_SMS_TO")
         _get_client().messages.create(
             body=f"POOL ALERT: {event.event_type} — {event.camera_id} at {event.timestamp}",
             from_=os.getenv("TWILIO_FROM_NUMBER"),
             to=to,
         )
         return True
"""
import logging
import os

logger = logging.getLogger(__name__)

_DEFAULT_TO = os.getenv("ALERT_SMS_TO", "+1234567890")


def send_sms(event, to_number: str = None) -> bool:
    """
    [STUB] Send an SMS alert via Twilio.
    Currently logs to console only. Add credentials to .env to enable.
    """
    recipient = to_number or _DEFAULT_TO
    logger.info(
        f"[SMS STUB] → {recipient} | "
        f"type={event.event_type} | camera={event.camera_id} | time={event.timestamp}"
    )
    return True

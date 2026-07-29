"""
Firebase Cloud Messaging push notification stub.

To enable real push notifications:
  1. pip install firebase-admin
  2. Add FIREBASE_CREDENTIALS_JSON path to .env
  3. Replace the stub body below with:

     import firebase_admin
     from firebase_admin import credentials, messaging

     cred = credentials.Certificate(os.getenv("FIREBASE_CREDENTIALS_JSON"))
     firebase_admin.initialize_app(cred)

     def send_push(event) -> bool:
         msg = messaging.Message(
             notification=messaging.Notification(
                 title=f"Pool Alert: {event.event_type}",
                 body=f"Camera {event.camera_id} at {event.timestamp}",
             ),
             token=os.getenv("FIREBASE_FCM_TOKEN"),
         )
         messaging.send(msg)
         return True
"""
import logging

logger = logging.getLogger(__name__)


def send_push(event) -> bool:
    """
    [STUB] Send a Firebase push notification.
    Currently logs to console only. Add credentials to .env to enable.
    """
    logger.info(
        f"[FCM STUB] Push notification → "
        f"type={event.event_type} | camera={event.camera_id} | time={event.timestamp}"
    )
    return True

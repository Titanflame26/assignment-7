import logging
from app.core.config import settings

def configure_logging():
    """ 
    Configure application-wide logging.
    """
    log_format= "%(asctime)s | %(levelname)s | %(name)s | %(message)s"

    logging.basicConfig(
        level=settings.LOG_LEVEL,
        format=log_format,
        datefmt="%Y-%m-%d %H:%M:%S",
        force=True,
    )

    logger = logging.getLogger("RAG-Assistant")
    logger.info(" ✅ Logging is configured.")
    return logger
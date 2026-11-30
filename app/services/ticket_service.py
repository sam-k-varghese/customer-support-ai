
from sqlalchemy.orm import Session

from app.repositories.ticket_repository import TicketRepository
from app.schemas.ticket import TicketCreate


class TicketService:

    def __init__(self, db: Session):
        self.ticket_repository = TicketRepository(db)

    def create_ticket(self, ticket_data: TicketCreate):
        return self.ticket_repository.create(ticket_data)

    def get_ticket(self, ticket_id: str):
        return self.ticket_repository.get_by_id(ticket_id)

    def get_tickets(self, limit: int = 50):
        return self.ticket_repository.get_all(limit)

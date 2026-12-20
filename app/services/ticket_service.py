
from sqlalchemy.orm import Session

from app.db.models.ticket import Ticket
from app.repositories.ticket_repository import TicketRepository
from app.schemas.ticket import TicketCreate, TicketUpdate


class TicketService:

    def __init__(self, db: Session):
        self.ticket_repository = TicketRepository(db)

    def create_ticket(self, ticket_data: TicketCreate) -> Ticket:
        return self.ticket_repository.create(ticket_data)

    def get_ticket(self, ticket_id: str) -> Ticket | None:
        return self.ticket_repository.get_by_id(ticket_id)

    def get_tickets(self, limit: int = 50) -> list[Ticket]:
        return self.ticket_repository.get_all(limit)

    def update_ticket(self, ticket: Ticket, changes: TicketUpdate) -> Ticket:
        return self.ticket_repository.update(ticket, changes)

    def delete_ticket(self, ticket: Ticket) -> None:
        self.ticket_repository.delete(ticket)

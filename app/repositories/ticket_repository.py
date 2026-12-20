
from sqlalchemy.orm import Session

from app.db.models.ticket import Ticket
from app.schemas.ticket import TicketCreate, TicketUpdate


class TicketRepository:

    def __init__(self, db: Session):
        self.db = db

    def create(self, ticket_data: TicketCreate) -> Ticket:
        ticket = Ticket(
            customer_name=ticket_data.customer_name,
            customer_email=str(ticket_data.customer_email),
            subject=ticket_data.subject,
            description=ticket_data.description,
        )

        self.db.add(ticket)
        self.db.commit()
        self.db.refresh(ticket)

        return ticket

    def get_by_id(self, ticket_id: str) -> Ticket | None:
        return (
            self.db.query(Ticket)
            .filter(Ticket.id == ticket_id)
            .first()
        )

    def get_all(self, limit: int = 50) -> list[Ticket]:
        return (
            self.db.query(Ticket)
            .order_by(Ticket.created_at.desc())
            .limit(limit)
            .all()
        )

    def update(self, ticket: Ticket, changes: TicketUpdate) -> Ticket:
        for field, value in changes.model_dump(exclude_unset=True).items():
            if field == "customer_email" and value is not None:
                value = str(value)
            setattr(ticket, field, value)
        self.db.commit()
        self.db.refresh(ticket)
        return ticket

    def delete(self, ticket: Ticket) -> None:
        self.db.delete(ticket)
        self.db.commit()

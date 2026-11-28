package Attack_Defence_Graph.org;

/**
 * Stores an edge investment and manages the shared spare budget.
 */
public class Defenders implements Cloneable {
    public static double spareBudget_D;
    private double investment;

    /**
     * Creates a defender for an edge.
     *
     * @param initialInvestment initial investment; must be non-negative
     * @throws IllegalArgumentException if the investment is negative
     */
    public Defenders(double initialInvestment) {
        if (initialInvestment < 0) {
            throw new IllegalArgumentException("The initial investment must be non-negative");
        }
        this.investment = initialInvestment;
    }

    /**
     * Copies this defender.
     *
     * @return a copy with the same investment value
     */
    @Override
    public Defenders clone() {
        try {
            return (Defenders) super.clone();
        } catch (CloneNotSupportedException ex) {
            throw new AssertionError("Defenders must be cloneable", ex);
        }
    }

    /** @return this edge's current investment */
    public double getInvest_D() {
        return investment;
    }

    /** @param investment new edge investment */
    public void setInvest_D(double investment) {
        this.investment = investment;
    }

    /**
     * Calculates a proposed investment using the shared spare budget.
     *
     * <p>This does not update the current investment. A covered request is deducted from the
     * shared budget; otherwise, the remaining budget is added to this edge's investment.
     *
     * @param amount requested additional investment
     * @return proposed total investment
     */
    public double addSpareInvestFor_D(double amount) {
        if (spareBudget_D - amount < 0) {
            return spareBudget_D + investment;
        }
        spareBudget_D -= amount;
        return amount + investment;
    }

    /**
     * Returns the investment assigned to this edge.
     *
     * @return current edge investment
     */
    public double totalInvest() {
        return getInvest_D();
    }
}

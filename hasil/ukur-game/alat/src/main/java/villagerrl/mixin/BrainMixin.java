package villagerrl.mixin;

import net.minecraft.world.entity.ai.Brain;
import net.minecraft.world.entity.schedule.Activity;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.Unique;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.ModifyVariable;
import villagerrl.VillagerRL;

@Mixin(Brain.class)
abstract class BrainMixin implements VillagerRL.Schedule {
  @Unique private Activity choice;

  @Override
  public void villagerrl$set(Activity choice) {
    this.choice = choice;
  }

  /** Semua jalan balik ke jadwal (tiap 20 tick, selesai panik, selesai raid) lewat method ini, jadi cukup diganti di sini. */
  @ModifyVariable(method = "updateActivityFromSchedule", at = @At("STORE"))
  private Activity villagerrl$replace(Activity scheduled) {
    return choice == null ? scheduled : choice;
  }
}

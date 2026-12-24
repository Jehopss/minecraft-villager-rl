package villagerrl.mixin;

import net.minecraft.ChatFormatting;
import net.minecraft.network.chat.Component;
import net.minecraft.server.level.ServerLevel;
import net.minecraft.world.entity.ai.memory.MemoryModuleType;
import net.minecraft.world.entity.npc.villager.Villager;
import net.minecraft.world.entity.schedule.Activity;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.Unique;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Inject;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfo;
import villagerrl.VillagerRL;

@Mixin(Villager.class)
abstract class VillagerMixin {
  @Unique private static final String LABEL = "villagerrl";
  @Unique private int hour = -1;   // jam keputusan terakhir, -1 = ikut jadwal bawaan
  @Unique private Activity choice;

  @Inject(method = "customServerAiStep", at = @At("HEAD"))
  private void villagerrl$decide(ServerLevel level, CallbackInfo ci) {
    Villager self = (Villager) (Object) this;
    boolean on = level.getGameRules().get(VillagerRL.ON) && !self.isBaby() && self.getBrain().hasMemoryValue(MemoryModuleType.JOB_SITE);
    int now = on ? VillagerRL.hour(level) : -1;
    if (now != hour) {
      hour = now;
      float[] obs = VillagerRL.observe(level, self);
      // HIDE = REST: pulang ke tempat tidurnya sendiri.
      choice = !on ? null : VillagerRL.decide.test(self, obs) ? Activity.WORK : Activity.REST;
      label(self, obs);
    }
    ((VillagerRL.Schedule) self.getBrain()).villagerrl$set(choice);   // tiap tick, karena Brain diganti baru waktu profesinya berubah
  }

  /** Pilihan policy dan alasannya di atas kepala, misalnya "HIDE (hour 10, hurt)". Nama dari pemain nggak ditimpa. */
  @Unique
  private void label(Villager self, float[] obs) {
    if (choice != null && self.getCustomName() == null) {
      self.addTag(LABEL);
    }
    if (!self.getTags().contains(LABEL)) {
      return;
    }
    boolean work = choice == Activity.WORK;
    String why = "hour " + hour + (obs[1] > 0 ? ", enemy" : "") + (obs[2] < 1 ? ", hurt" : "") + (obs[3] > 0 ? ", raid" : "");
    self.setCustomName(choice == null ? null : Component.literal((work ? "WORK (" : "HIDE (") + why + ")")
        .withStyle(work ? ChatFormatting.GREEN : ChatFormatting.GOLD));
    self.setCustomNameVisible(choice != null);
    if (choice == null) {
      self.removeTag(LABEL);
    }
  }
}
